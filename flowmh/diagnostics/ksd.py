from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp


def ksd_imq_u_stat(
    samples: jax.Array, log_prob_fn: Callable[[jax.Array], jax.Array], beta: float = -0.5
) -> jax.Array:
    """Kernelized Stein Discrepancy (IMQ kernel), U-statistic estimate.

    This is a lightweight implementation intended for testing/diagnostics.
    """
    if samples.ndim != 2:
        raise ValueError("samples must be [N, d]")
    n, d = samples.shape
    beta_ = -beta

    grad = jax.vmap(jax.grad(log_prob_fn))(samples)  # [N, d]

    def disc(i: int, j: int) -> jax.Array:
        x = samples[i]
        y = samples[j]
        dx = grad[i]
        dy = grad[j]
        diff = x - y
        dot = jnp.dot(diff, diff)
        term1 = -4.0 * beta_ * (beta_ + 1.0) * dot / ((1.0 + dot) ** (beta_ + 2.0))
        term2 = 2.0 * beta_ * (d + jnp.dot(dx - dy, diff)) / ((1.0 + dot) ** (1.0 + beta_))
        term3 = jnp.dot(dx, dy) / ((1.0 + dot) ** beta_)
        return term1 + term2 + term3

    idx = jnp.arange(n)
    disc_mat = jax.vmap(lambda i: jax.vmap(lambda j: disc(i, j))(idx))(idx)
    disc_sum = disc_mat.sum() - jnp.trace(disc_mat)
    return disc_sum / (n * (n - 1))
