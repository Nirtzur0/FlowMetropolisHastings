from __future__ import annotations

from typing import Protocol

import jax


class Target(Protocol):
    """User boundary: target distribution up to a normalizing constant.

    MVP contract uses vector-valued states (`jax.Array`). PyTree support is added in later milestones.
    """

    def log_prob(self, x: jax.Array) -> jax.Array: ...
