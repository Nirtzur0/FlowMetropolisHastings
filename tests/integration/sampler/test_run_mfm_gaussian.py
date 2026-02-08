import jax
import jax.numpy as jnp
import pytest

from flowmh.sampler.mfm_sampler import run_mfm
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_mfm_gaussian__runs_and_produces_reasonable_moments() -> None:
    # Arrange
    key = jax.random.PRNGKey(0)
    dim = 2
    n_chains = 16
    n_steps = 80
    log_prob = make_gaussian_log_prob_single(dim=dim)
    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=9,
        local_step_size=0.1,
        enable_tempering=True,
        checkpoint_dir=None,
        checkpoint_every=0,
        ess_frac=0.9,
        max_bisect_iter=20,
    )

    # Act
    out = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)

    # Assert
    assert out.samples.shape == (n_steps, n_chains, dim)
    assert jnp.isfinite(out.samples).all()
    assert jnp.isfinite(out.flow_losses).all()
    assert float(out.betas[-1]) == 1.0  # base==target => ESS always allows jump to 1

    burn = 20
    xs = out.samples[burn:].reshape((-1, dim))
    mean = xs.mean(axis=0)
    var = xs.var(axis=0)

    assert bool(jnp.all(jnp.abs(mean) < 0.15)), mean
    assert bool(jnp.all(jnp.abs(var - 1.0) < 0.25)), var


def test_mfm_gaussian__deterministic_given_seed() -> None:
    # Arrange
    key = jax.random.PRNGKey(123)
    dim = 2
    log_prob = make_gaussian_log_prob_single(dim=dim)
    cfg = make_mfm_cfg(
        n_steps=30,
        n_chains=8,
        dim=dim,
        kq=4,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=None,
        checkpoint_every=0,
    )

    # Act
    out1 = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)
    out2 = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)

    # Assert
    assert jnp.array_equal(out1.samples, out2.samples)
    assert jnp.array_equal(out1.betas, out2.betas)
