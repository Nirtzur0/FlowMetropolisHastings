from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class SoftplusTransform:
    """Elementwise softplus transform: x = softplus(u) maps R -> (0, inf)."""

    def forward(self, u: jax.Array) -> jax.Array:
        return jax.nn.softplus(u)

    def inverse(self, x: jax.Array) -> jax.Array:
        x = jnp.asarray(x)
        # Stable inverse of softplus:
        # softplus(u)=log(1+exp(u)) => u=log(exp(x)-1)
        # Use log(expm1(x)).
        return jnp.log(jnp.expm1(x))

    def forward_log_det_jacobian(self, u: jax.Array) -> jax.Array:
        # d/du softplus(u) = sigmoid(u)
        # For elementwise transform, log|det J| = sum log(sigmoid(u)).
        u = jnp.asarray(u)
        return jnp.sum(jnp.log(jax.nn.sigmoid(u)))
