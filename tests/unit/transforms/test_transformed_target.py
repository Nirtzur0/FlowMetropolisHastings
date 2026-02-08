import jax
import jax.numpy as jnp
import pytest

from flowmh.targets.transformed import TransformedTarget
from flowmh.transforms.softplus import SoftplusTransform

pytestmark = pytest.mark.unit


def test_transformed_target__log_prob_u__matches_manual_change_of_vars() -> None:
    tr = SoftplusTransform()

    def log_prob_x(x: jax.Array) -> jax.Array:
        # Unnormalized Exp(1) on (0,inf): log p(x) = -x
        # Accept vector input and return scalar.
        return -jnp.sum(x)

    tgt = TransformedTarget(transform=tr, log_prob_x=log_prob_x)

    u = jnp.array([0.1, -1.2, 2.0])
    x = jax.nn.softplus(u)
    manual = -jnp.sum(x) + jnp.sum(jnp.log(jax.nn.sigmoid(u)))
    assert float(jnp.abs(tgt.log_prob_u(u) - manual)) < 1e-6
