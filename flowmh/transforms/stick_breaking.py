from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class StickBreakingTransform:
    """Stick-breaking transform from R^(K-1) to simplex in R^K."""

    n_categories: int
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.n_categories < 2:
            raise ValueError("n_categories must be >= 2")
        if self.eps <= 0.0:
            raise ValueError("eps must be > 0")

    @property
    def unconstrained_dim(self) -> int:
        return self.n_categories - 1

    def forward(self, u: jax.Array) -> jax.Array:
        u = jnp.asarray(u)
        if u.shape != (self.unconstrained_dim,):
            raise ValueError(f"Expected shape ({self.unconstrained_dim},), got {tuple(u.shape)}")

        v = jax.nn.sigmoid(u)
        one_minus_v = 1.0 - v
        prefix = jnp.concatenate([jnp.ones((1,), dtype=u.dtype), jnp.cumprod(one_minus_v[:-1])])
        x_first = v * prefix
        x_last = jnp.prod(one_minus_v)
        return jnp.concatenate([x_first, x_last[None]])

    def inverse(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        if x.shape != (self.n_categories,):
            raise ValueError(f"Expected shape ({self.n_categories},), got {tuple(x.shape)}")
        if bool(jnp.any(x <= 0.0)):
            raise ValueError("simplex coordinates must be strictly positive")
        if not bool(jnp.abs(jnp.sum(x) - 1.0) <= 1e-6):
            raise ValueError("simplex coordinates must sum to 1 within tolerance")

        prev_sum = jnp.concatenate([jnp.zeros((1,), dtype=x.dtype), jnp.cumsum(x[:-1])[:-1]])
        remaining = 1.0 - prev_sum
        v = x[:-1] / remaining
        v = jnp.clip(v, self.eps, 1.0 - self.eps)
        return jnp.log(v) - jnp.log1p(-v)

    def forward_log_det_jacobian(self, u: jax.Array) -> jax.Array:
        u = jnp.asarray(u)
        if u.shape != (self.unconstrained_dim,):
            raise ValueError(f"Expected shape ({self.unconstrained_dim},), got {tuple(u.shape)}")

        idx = jnp.arange(1, self.n_categories, dtype=u.dtype)
        return jnp.sum(jax.nn.log_sigmoid(u) + (self.n_categories - idx) * jax.nn.log_sigmoid(-u))
