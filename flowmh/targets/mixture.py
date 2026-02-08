from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


def _diag_normal_logpdf(x: jax.Array, mean: jax.Array, std: jax.Array) -> jax.Array:
    # x, mean, std: [dim]
    z = (x - mean) / std
    return -0.5 * jnp.sum(z * z) - jnp.sum(jnp.log(std)) - 0.5 * x.shape[0] * jnp.log(2.0 * jnp.pi)


@dataclass(frozen=True, slots=True)
class DiagGaussianMixtureTarget:
    """Mixture of diagonal Gaussians in R^d."""

    modes: jax.Array  # [K, dim]
    stds: jax.Array  # [K, dim]
    weights: jax.Array  # [K] simplex

    def __post_init__(self) -> None:
        if self.modes.ndim != 2:
            raise ValueError("modes must be [K, dim]")
        if self.stds.shape != self.modes.shape:
            raise ValueError("stds must match modes shape")
        if self.weights.ndim != 1 or self.weights.shape[0] != self.modes.shape[0]:
            raise ValueError("weights must be [K]")

    @property
    def dim(self) -> int:
        return int(self.modes.shape[1])

    def log_prob(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected shape ({self.dim},), got {x.shape}")

        logw = jnp.log(self.weights)
        comps = jax.vmap(_diag_normal_logpdf, in_axes=(None, 0, 0))(x, self.modes, self.stds)
        return logsumexp(logw + comps)

    def sample(self, key: jax.Array) -> jax.Array:
        key_choice, key_noise = jax.random.split(key)
        k = jax.random.choice(key_choice, self.weights.shape[0], p=self.weights)
        eps = jax.random.normal(key_noise, shape=(self.dim,))
        return self.modes[k] + self.stds[k] * eps


def make_4_mode_mixture() -> DiagGaussianMixtureTarget:
    modes = 8.0 * jnp.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    stds = jnp.ones_like(modes)
    weights = jnp.ones((4,)) / 4.0
    return DiagGaussianMixtureTarget(modes=modes, stds=stds, weights=weights)
