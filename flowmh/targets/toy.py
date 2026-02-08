from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class StdNormalTarget:
    dim: int

    def log_prob(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        if x.shape != (self.dim,):
            raise ValueError(f"Expected shape ({self.dim},), got {x.shape}")
        return -0.5 * jnp.dot(x, x)

    def sample(self, key: jax.Array) -> jax.Array:
        return jax.random.normal(key, shape=(self.dim,))
