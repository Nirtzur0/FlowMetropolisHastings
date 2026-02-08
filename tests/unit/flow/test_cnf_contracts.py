import math

import jax
import jax.numpy as jnp
import pytest

from flowmh.config import CNFConfig
from flowmh.flow.cnf import cnf_forward_and_logdet, cnf_inverse_and_logdet

pytestmark = [pytest.mark.unit, pytest.mark.slow]


class _LinearVF:
    """Dummy model with v(x,t)=x (independent of t,beta).

    This yields a known closed-form:
      x(1) = exp(1) * x(0)
      log|det J| = dim * 1
    """

    @staticmethod
    def apply(_params: object, x: jax.Array, _t: jax.Array, _beta: jax.Array) -> jax.Array:
        return x


def test_cnf_forward_inverse__linear_vf__roundtrip_and_logdet_sign() -> None:
    dim = 3
    cfg = CNFConfig(num_time_steps=8, rtol=1e-6, atol=1e-6, mxstep=1_000, trace_estimator="exact")

    u0 = jnp.array([0.2, -0.5, 1.0], dtype=jnp.float32)
    beta = jnp.array(1.0, dtype=jnp.float32)
    key = jax.random.PRNGKey(0)

    x1, ldj_fwd = cnf_forward_and_logdet(
        model=_LinearVF(),  # type: ignore[arg-type]
        params=None,
        u0=u0,
        beta=beta,
        key=key,
        cfg=cfg,
    )
    u0_hat, ldj_inv = cnf_inverse_and_logdet(
        model=_LinearVF(),  # type: ignore[arg-type]
        params=None,
        x1=x1,
        beta=beta,
        key=key,
        cfg=cfg,
    )

    assert bool(jnp.allclose(u0, u0_hat, atol=1e-4, rtol=1e-4))
    assert float(jnp.abs(ldj_fwd - dim)) < 5e-3
    assert float(jnp.abs(ldj_inv + dim)) < 5e-3
    assert float(jnp.abs(ldj_fwd + ldj_inv)) < 5e-3


def test_cnf_forward__linear_vf__matches_closed_form_solution() -> None:
    dim = 2
    cfg = CNFConfig(num_time_steps=8, rtol=1e-6, atol=1e-6, mxstep=1_000, trace_estimator="exact")

    u0 = jnp.array([1.0, -2.0], dtype=jnp.float32)
    beta = jnp.array(0.3, dtype=jnp.float32)

    x1, ldj_fwd = cnf_forward_and_logdet(
        model=_LinearVF(),  # type: ignore[arg-type]
        params=None,
        u0=u0,
        beta=beta,
        key=jax.random.PRNGKey(0),
        cfg=cfg,
    )

    expected = math.e * u0
    assert bool(jnp.allclose(x1, expected, atol=1e-4, rtol=1e-4))
    assert float(jnp.abs(ldj_fwd - dim)) < 5e-3
