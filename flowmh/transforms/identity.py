from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class IdentityTransform:
    def forward(self, u: jax.Array) -> jax.Array:
        return u

    def inverse(self, x: jax.Array) -> jax.Array:
        return x

    def forward_log_det_jacobian(self, u: jax.Array) -> jax.Array:
        return jnp.zeros((), dtype=jnp.asarray(u).dtype)
