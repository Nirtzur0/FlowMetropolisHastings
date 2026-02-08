from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from flowmh.transforms.protocols import Transform


@dataclass(frozen=True, slots=True)
class TransformedTarget:
    """Change-of-variables wrapper.

    If the user defines a target density in constrained space x with log_prob_x(x),
    and x = f(u) is a transform from unconstrained u, then the induced density in u is:

      log_prob_u(u) = log_prob_x(f(u)) + log|det J_f(u)|.
    """

    transform: Transform
    log_prob_x: Callable[[jax.Array], jax.Array]

    def log_prob_u(self, u: jax.Array) -> jax.Array:
        x = self.transform.forward(u)
        return jnp.asarray(self.log_prob_x(x)) + jnp.asarray(
            self.transform.forward_log_det_jacobian(u)
        )
