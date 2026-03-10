from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np

from flowmh.targets.mixture import DiagGaussianMixtureTarget


def make_16_mode_mixture() -> DiagGaussianMixtureTarget:
    """Recreate the 16-mode synthetic benchmark used in the reference MFM repo."""
    key_mode, key_var, key_weight = jax.random.split(jax.random.PRNGKey(0), 3)
    lim = 16.0
    dim = 2
    n_modes = 16
    modes = jax.random.uniform(
        key_mode,
        shape=(n_modes, dim),
        minval=-0.8 * lim,
        maxval=0.8 * lim,
    )
    variances = jnp.exp(0.5 * jax.random.normal(key_var, shape=(n_modes, dim)))
    stds = jnp.sqrt(variances)
    weights = jax.random.dirichlet(key_weight, 4.0 * jnp.ones((n_modes,)))
    return DiagGaussianMixtureTarget(modes=modes, stds=stds, weights=weights)


@dataclass(frozen=True, slots=True)
class AllenCahnFieldTarget:
    """1D discretized stochastic Allen-Cahn benchmark from the MFM paper."""

    dim: int
    a: float = 0.1
    beta: float = 20.0
    boundary_value: float = 0.0

    def _potential(self, x: jax.Array) -> jax.Array:
        coef = self.a * self.dim
        diffs = 1.0 - jnp.square(x)
        return jnp.dot(diffs, diffs) / (4.0 * coef)

    def _coupling(self, x: jax.Array) -> jax.Array:
        x_pad = jnp.pad(
            jnp.asarray(x),
            pad_width=1,
            mode="constant",
            constant_values=self.boundary_value,
        )
        diffs = x_pad[1:] - x_pad[:-1]
        coef = self.a * self.dim
        return 0.5 * coef * jnp.dot(diffs, diffs)

    def log_prob(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected shape ({self.dim},), got {x.shape}")
        return -self.beta * (self._coupling(x) + self._potential(x))

    def magnetization(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        return jnp.mean(x)


def _get_bin_counts(points: np.ndarray, num_bins_per_dim: int) -> np.ndarray:
    scaled = points * num_bins_per_dim
    counts = np.zeros((num_bins_per_dim, num_bins_per_dim), dtype=np.float64)
    for elem in scaled:
        row_f, col_f = np.floor(elem)
        row = int(row_f)
        col = int(col_f)
        if row == num_bins_per_dim:
            row -= 1
        if col == num_bins_per_dim:
            col -= 1
        counts[row, col] += 1.0
    return counts


def _get_bin_vals(num_bins: int) -> jax.Array:
    coords = np.array(
        [(row, col) for row in range(num_bins) for col in range(num_bins)],
        dtype=np.float32,
    )
    return jnp.asarray(coords)


def _kernel(
    x: jax.Array,
    y: jax.Array,
    *,
    signal_variance: float,
    num_grid_per_dim: int,
    raw_length_scale: float,
) -> jax.Array:
    distance = jnp.linalg.norm(x - y, ord=2) / (num_grid_per_dim * raw_length_scale)
    return signal_variance * jnp.exp(-distance)


def _gram(
    xs: jax.Array,
    *,
    signal_variance: float,
    num_grid_per_dim: int,
    raw_length_scale: float,
) -> jax.Array:
    return jax.vmap(
        lambda x: jax.vmap(
            lambda y: _kernel(
                x,
                y,
                signal_variance=signal_variance,
                num_grid_per_dim=num_grid_per_dim,
                raw_length_scale=raw_length_scale,
            )
        )(xs)
    )(xs)


def _poisson_process_log_likelihood(
    latent_function: jax.Array,
    *,
    bin_area: float,
    flat_bin_counts: jax.Array,
) -> jax.Array:
    return jnp.sum(latent_function * flat_bin_counts - bin_area * jnp.exp(latent_function))


def _white_from_latents(
    latents: jax.Array,
    *,
    const_mean: float,
    cholesky_gram: jax.Array,
) -> jax.Array:
    return jsp_linalg.solve_triangular(
        cholesky_gram,
        latents - const_mean,
        lower=True,
    )


@dataclass(frozen=True)
class LogGaussianCoxPinesTarget:
    """Log-Gaussian Cox posterior benchmark using the Finnish pines dataset."""

    dim: int = 1600
    grid_size: int = 40
    signal_variance: float = 1.91
    beta: float = 1.0 / 33.0
    file_path: str | None = None
    points_path: str = field(init=False)
    flat_bin_counts: jax.Array = field(init=False)
    bin_area: float = field(init=False)
    bin_vals: jax.Array = field(init=False)
    gram: jax.Array = field(init=False)
    cholesky_gram: jax.Array = field(init=False)
    mu_zero: float = field(init=False)
    unwhitened_gaussian_log_normalizer: float = field(init=False)

    def __post_init__(self) -> None:
        if self.dim != self.grid_size * self.grid_size:
            raise ValueError("dim must equal grid_size * grid_size")

        path = self._resolve_points_path(self.file_path)
        points = np.loadtxt(path, delimiter=",", dtype=np.float64)
        counts = _get_bin_counts(points, self.grid_size)
        bin_vals = _get_bin_vals(self.grid_size)
        gram = _gram(
            bin_vals,
            signal_variance=self.signal_variance,
            num_grid_per_dim=self.grid_size,
            raw_length_scale=self.beta,
        )
        cholesky_gram = jnp.linalg.cholesky(gram)

        object.__setattr__(self, "points_path", str(path))
        object.__setattr__(self, "flat_bin_counts", jnp.asarray(counts.reshape((self.dim,))))
        object.__setattr__(self, "bin_area", 1.0 / float(self.dim))
        object.__setattr__(self, "bin_vals", bin_vals)
        object.__setattr__(self, "gram", gram)
        object.__setattr__(self, "cholesky_gram", cholesky_gram)
        object.__setattr__(self, "mu_zero", float(np.log(126.0) - 0.5 * self.signal_variance))
        object.__setattr__(
            self,
            "unwhitened_gaussian_log_normalizer",
            float(
                -0.5 * self.dim * np.log(2.0 * np.pi)
                - jnp.sum(jnp.log(jnp.abs(jnp.diag(cholesky_gram))))
            ),
        )

    @staticmethod
    def _resolve_points_path(file_path: str | None) -> Path:
        if file_path is not None:
            return Path(file_path)
        with resources.as_file(
            resources.files("flowmh.targets.data").joinpath("finpines.csv")
        ) as path:
            return path

    def prior_log_prob(self, latents: jax.Array) -> jax.Array:
        white = _white_from_latents(
            latents,
            const_mean=self.mu_zero,
            cholesky_gram=self.cholesky_gram,
        )
        return -0.5 * jnp.sum(white * white) + self.unwhitened_gaussian_log_normalizer

    def likelihood_log_prob(self, latents: jax.Array) -> jax.Array:
        return _poisson_process_log_likelihood(
            latents,
            bin_area=self.bin_area,
            flat_bin_counts=self.flat_bin_counts,
        )

    def log_prob(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected shape ({self.dim},), got {x.shape}")
        return self.prior_log_prob(x) + self.likelihood_log_prob(x)


def make_allen_cahn_target(
    *, dim: int = 64, a: float = 0.1, beta: float = 20.0
) -> AllenCahnFieldTarget:
    return AllenCahnFieldTarget(dim=dim, a=a, beta=beta)


def make_lgcp_pines_target(*, file_path: str | None = None) -> LogGaussianCoxPinesTarget:
    return LogGaussianCoxPinesTarget(file_path=file_path)
