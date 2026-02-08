from __future__ import annotations

import jax
import jax.numpy as jnp


def mmd_rbf(x: jax.Array, y: jax.Array, sigma2: float = 1.0) -> jax.Array:
    """Unbiased squared MMD with an RBF kernel.

    x: [N, d], y: [N, d]
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be [N, d]")
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    n = x.shape[0]

    def k(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.exp(-0.5 * jnp.sum((a - b) ** 2) / sigma2)

    k_xx = jax.vmap(lambda a: jax.vmap(lambda b: k(a, b))(x))(x)
    k_yy = jax.vmap(lambda a: jax.vmap(lambda b: k(a, b))(y))(y)
    k_xy = jax.vmap(lambda a: jax.vmap(lambda b: k(a, b))(y))(x)

    sum_xx = (k_xx.sum() - jnp.trace(k_xx)) / (n * (n - 1))
    sum_yy = (k_yy.sum() - jnp.trace(k_yy)) / (n * (n - 1))
    sum_xy = k_xy.mean()
    return sum_xx - 2.0 * sum_xy + sum_yy
