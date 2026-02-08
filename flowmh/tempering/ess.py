from __future__ import annotations

import jax
import jax.numpy as jnp

from flowmh.config import ESSTemperingConfig


def effective_sample_size_from_logw(logw: jax.Array) -> jax.Array:
    """ESS(logw) for unnormalized weights in log space.

    Returns ESS in [1, N].
    """
    logw = jnp.asarray(logw)
    logw = logw - jnp.max(logw)
    w = jnp.exp(logw)
    w = w / jnp.sum(w)
    return 1.0 / jnp.sum(w * w)


def next_beta_from_ess(
    *,
    beta_prev: jax.Array,
    log_ratio: jax.Array,  # [N] log(pi/pi0)(x_i) at current particles
    cfg: ESSTemperingConfig,
) -> jax.Array:
    """Compute the next beta in (beta_prev, 1] such that ESS ~= cfg.ess_frac * N.

    Uses a bisection search on beta.
    """
    beta_prev = jnp.asarray(beta_prev)
    log_ratio = jnp.asarray(log_ratio)
    n = log_ratio.shape[0]
    target_ess = cfg.ess_frac * float(n)

    def ess_at(beta: jax.Array) -> jax.Array:
        logw = (beta - beta_prev) * log_ratio
        return effective_sample_size_from_logw(logw)

    # If we can jump to 1.0 without dropping ESS too much, do it.
    if bool(ess_at(jnp.array(1.0, dtype=beta_prev.dtype)) >= target_ess):
        return jnp.array(1.0, dtype=beta_prev.dtype)

    lo = beta_prev
    hi = jnp.array(1.0, dtype=beta_prev.dtype)

    def body(i: int, bounds: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo_, hi_ = bounds
        mid = 0.5 * (lo_ + hi_)
        ess_mid = ess_at(mid)
        # If ESS still too high, we can increase beta.
        lo2, hi2 = jax.lax.cond(
            ess_mid >= target_ess,
            lambda _: (mid, hi_),
            lambda _: (lo_, mid),
            operand=None,
        )
        return lo2, hi2

    lo, hi = jax.lax.fori_loop(0, cfg.max_bisect_iter, body, (lo, hi))
    beta = lo
    beta = jnp.minimum(jnp.maximum(beta, beta_prev), jnp.array(1.0, dtype=beta_prev.dtype))
    # If the interval is tiny, snap to 1.0 to avoid stagnation.
    beta = jax.lax.cond((hi - lo) < cfg.tol, lambda _: hi, lambda _: beta, operand=None)
    return beta
