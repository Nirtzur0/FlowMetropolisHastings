from __future__ import annotations

from typing import Protocol

import jax


class Transform(Protocol):
    """A differentiable, invertible transform x = f(u) with log-det Jacobians."""

    def forward(self, u: jax.Array) -> jax.Array: ...

    def inverse(self, x: jax.Array) -> jax.Array: ...

    def forward_log_det_jacobian(self, u: jax.Array) -> jax.Array: ...
