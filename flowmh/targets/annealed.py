from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class AnnealedTarget:
    """Geometric-tempered target: pi_beta(x) ∝ pi(x)^beta * pi0(x)^(1-beta).

    This wraps:
    - `target_log_prob(x)` for the unnormalized target log density
    - `base_log_prob(x)` for the base distribution log density (must be normalizable for ESS tempering)

    Note: `log_prob_beta` omits the normalization constant, which is not needed for MH ratios.
    """

    target_log_prob: Callable[[jax.Array], jax.Array]
    base_log_prob: Callable[[jax.Array], jax.Array]

    def log_prob_beta(self, x: jax.Array, beta: jax.Array) -> jax.Array:
        beta = jnp.asarray(beta)
        return beta * self.target_log_prob(x) + (1.0 - beta) * self.base_log_prob(x)

    def log_ratio(self, x: jax.Array) -> jax.Array:
        """log(pi/pi0) at x, used for ESS tempering updates."""
        return self.target_log_prob(x) - self.base_log_prob(x)
