import jax.numpy as jnp
import pytest

from flowmh.transforms.softplus import SoftplusTransform

pytestmark = pytest.mark.unit


def test_softplus_transform__roundtrip__approx() -> None:
    tr = SoftplusTransform()
    u = jnp.array([-3.0, -0.5, 0.0, 0.5, 3.0])
    x = tr.forward(u)
    u2 = tr.inverse(x)
    assert bool(jnp.allclose(u, u2, atol=1e-5, rtol=1e-5))
