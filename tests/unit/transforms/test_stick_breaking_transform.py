from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from flowmh.transforms.stick_breaking import StickBreakingTransform

pytestmark = pytest.mark.unit


def test_stick_breaking_transform__forward__maps_to_simplex() -> None:
    tr = StickBreakingTransform(n_categories=4)
    u = jnp.array([-1.0, 0.2, 1.1], dtype=jnp.float32)
    x = tr.forward(u)

    assert x.shape == (4,)
    assert bool(jnp.all(x > 0.0))
    assert bool(jnp.isclose(jnp.sum(x), 1.0, atol=1e-6, rtol=1e-6))


def test_stick_breaking_transform__roundtrip__approx() -> None:
    tr = StickBreakingTransform(n_categories=5)
    u = jnp.array([-2.0, -0.3, 0.1, 1.7], dtype=jnp.float32)
    u2 = tr.inverse(tr.forward(u))
    assert bool(jnp.allclose(u, u2, atol=1e-5, rtol=1e-5))


def test_stick_breaking_transform__logdet__matches_autodiff_jacobian() -> None:
    tr = StickBreakingTransform(n_categories=4)
    u = jnp.array([-0.7, 0.4, 1.2], dtype=jnp.float32)

    def first_k_minus_one(z: jax.Array) -> jax.Array:
        return tr.forward(z)[:-1]

    jac = jax.jacfwd(first_k_minus_one)(u)
    logdet_numeric = jnp.log(jnp.abs(jnp.linalg.det(jac)))
    logdet_analytic = tr.forward_log_det_jacobian(u)

    assert bool(jnp.allclose(logdet_analytic, logdet_numeric, atol=1e-5, rtol=1e-5))


def test_stick_breaking_transform__inverse__rejects_invalid_simplex() -> None:
    tr = StickBreakingTransform(n_categories=3)

    with pytest.raises(ValueError):
        _ = tr.inverse(jnp.array([0.6, 0.6, -0.2], dtype=jnp.float32))

    with pytest.raises(ValueError):
        _ = tr.inverse(jnp.array([0.3, 0.3, 0.3], dtype=jnp.float32))
