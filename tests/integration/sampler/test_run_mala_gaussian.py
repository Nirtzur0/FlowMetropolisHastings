import jax
import jax.numpy as jnp
import pytest

from flowmh.sampler.mala_sampler import run_mala
from tests.helpers.factories import (
    make_gaussian_log_prob_batch,
    make_run_cfg,
    zeros_init_positions,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_mala_gaussian__moments__close_to_standard_normal() -> None:
    # Arrange
    key = jax.random.PRNGKey(0)
    n_chains = 64
    dim = 2
    log_prob = make_gaussian_log_prob_batch(dim=dim)
    cfg = make_run_cfg(n_steps=2000, n_chains=n_chains, step_size=0.1)
    init = zeros_init_positions(n_chains=n_chains, dim=dim)

    # Act
    out = run_mala(key, init, log_prob, cfg)

    # Assert
    burn = 500
    xs = out.samples[burn:, :, :].reshape((-1, dim))
    mean = xs.mean(axis=0)
    var = xs.var(axis=0)

    assert bool(jnp.all(jnp.abs(mean) < 0.08)), mean
    assert bool(jnp.all(jnp.abs(var - 1.0) < 0.12)), var


def test_mala_gaussian__deterministic_given_seed() -> None:
    # Arrange
    key = jax.random.PRNGKey(123)
    n_chains = 8
    dim = 2
    log_prob = make_gaussian_log_prob_batch(dim=dim)
    cfg = make_run_cfg(n_steps=200, n_chains=n_chains, step_size=0.1)
    init = zeros_init_positions(n_chains=n_chains, dim=dim)

    # Act
    out1 = run_mala(key, init, log_prob, cfg)
    out2 = run_mala(key, init, log_prob, cfg)

    # Assert
    assert jnp.array_equal(out1.samples, out2.samples)
    assert float(out1.acceptance_rate) == float(out2.acceptance_rate)
