import jax
import jax.numpy as jnp
import pytest

from flowmh.targets.paper import (
    make_16_mode_mixture,
    make_allen_cahn_target,
    make_lgcp_pines_target,
)

pytestmark = pytest.mark.unit


def test_make_16_mode_mixture__is_deterministic_and_normalized() -> None:
    target_a = make_16_mode_mixture()
    target_b = make_16_mode_mixture()

    assert target_a.modes.shape == (16, 2)
    assert target_a.stds.shape == (16, 2)
    assert target_a.weights.shape == (16,)
    assert bool(jnp.array_equal(target_a.modes, target_b.modes))
    assert bool(jnp.array_equal(target_a.stds, target_b.stds))
    assert bool(jnp.array_equal(target_a.weights, target_b.weights))
    assert float(jnp.abs(target_a.weights.sum() - 1.0)) < 1e-6


def test_allen_cahn_target__is_sign_symmetric() -> None:
    target = make_allen_cahn_target(dim=8)
    x = jnp.linspace(-0.8, 0.8, target.dim)

    assert float(target.log_prob(x)) == pytest.approx(float(target.log_prob(-x)))
    assert float(target.magnetization(x)) == pytest.approx(-float(target.magnetization(-x)))


def test_lgcp_pines_target__loads_data_and_returns_finite_log_prob() -> None:
    target = make_lgcp_pines_target()
    x = target.mu_zero + target.cholesky_gram @ jax.random.normal(
        jax.random.PRNGKey(0), (target.dim,)
    )

    assert target.dim == 1600
    assert int(target.flat_bin_counts.sum()) == 126
    assert jnp.isfinite(target.log_prob(x))
