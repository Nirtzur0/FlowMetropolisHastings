import jax
import jax.numpy as jnp
import pytest

from flowmh.config import ESSTemperingConfig
from flowmh.tempering.ess import effective_sample_size_from_logw, next_beta_from_ess

pytestmark = pytest.mark.unit


def test_effective_sample_size_from_logw__uniform__equals_n() -> None:
    logw = jnp.zeros((10,))
    ess = effective_sample_size_from_logw(logw)
    assert float(ess) == 10.0


def test_next_beta_from_ess__monotone_and_reaches_1_when_possible() -> None:
    # log_ratio all zeros -> weights constant for any beta => ESS always N => beta jumps to 1
    cfg = ESSTemperingConfig(ess_frac=0.95, max_bisect_iter=10)
    beta1 = next_beta_from_ess(beta_prev=jnp.array(0.0), log_ratio=jnp.zeros((32,)), cfg=cfg)
    assert float(beta1) == 1.0


def test_next_beta_from_ess__reduces_ess_to_target_band() -> None:
    # Construct a log_ratio that creates weight variance as beta increases.
    key = jax.random.PRNGKey(0)
    log_ratio = jax.random.normal(key, shape=(128,))

    cfg = ESSTemperingConfig(ess_frac=0.7, max_bisect_iter=60, tol=1e-8)
    beta_prev = jnp.array(0.0)
    beta_next = next_beta_from_ess(beta_prev=beta_prev, log_ratio=log_ratio, cfg=cfg)
    assert 0.0 <= float(beta_next) <= 1.0
    assert float(beta_next) > 0.0

    logw = (beta_next - beta_prev) * log_ratio
    ess = float(effective_sample_size_from_logw(logw))
    target = cfg.ess_frac * 128.0
    # Bisection is approximate; accept a modest tolerance band.
    assert ess <= target + 5.0
    assert ess >= target - 10.0
