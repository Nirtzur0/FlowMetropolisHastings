import jax
import jax.numpy as jnp
import pytest

from flowmh.config import CNFConfig, GlobalFlowKernelConfig, VectorFieldNetConfig
from flowmh.flow.cnf import cnf_forward_and_logdet, cnf_inverse_and_logdet
from flowmh.flow.training import create_flow_state
from flowmh.kernels.global_flow import global_flow_step
from flowmh.kernels.mala import MALAState
from flowmh.targets.toy import StdNormalTarget

pytestmark = [pytest.mark.unit, pytest.mark.slow]


def test_global_flow_step__imh__standard_normal_target__always_accepts_and_matches_expected_proposal() -> (
    None
):
    dim = 2
    beta = jnp.array(1.0, dtype=jnp.float32)
    key = jax.random.PRNGKey(0)

    base = StdNormalTarget(dim=dim)

    def log_prob(x: jax.Array) -> jax.Array:
        # Target == base => IMH with base proposals should always accept (log_alpha==0 => accept prob 1).
        return base.log_prob(x)

    # Use the default VectorFieldNet initialization, which yields a zero vector field due to zero-initialized
    # final layers. This makes the CNF the identity transform (up to numerical tolerance).
    flow_state = create_flow_state(
        key=jax.random.PRNGKey(123),
        dim=dim,
        target_log_prob=log_prob,
        base_log_prob=base.log_prob,
        net_cfg=VectorFieldNetConfig(fourier_dim=8, hidden_x=(8,), hidden_t=(8,), hidden_xt=(8,)),
        train_cfg=flow_state_cfg(),
    )

    x0 = jnp.array([0.25, -0.5], dtype=jnp.float32)
    logp0, grad0 = jax.value_and_grad(log_prob)(x0)
    state0 = MALAState(position=x0, log_prob=logp0, grad_log_prob=grad0)

    cnf_cfg = CNFConfig(
        num_time_steps=4, rtol=1e-6, atol=1e-6, mxstep=1_000, trace_estimator="exact"
    )
    kernel_cfg = GlobalFlowKernelConfig(kind="imh", step_scale=None)

    state1, accepted = global_flow_step(
        key=key,
        state=state0,
        log_prob_fn=log_prob,
        base_log_prob_fn=base.log_prob,
        model=flow_state.model,  # type: ignore[arg-type]
        params=flow_state.params,
        beta=beta,
        cnf_cfg=cnf_cfg,
        cfg=kernel_cfg,
    )

    assert bool(accepted) is True

    # Reconstruct the expected proposal for the identity CNF:
    # key splits: key_inv, key_prop, key_fwd, key_acc. IMH uses key_prop for u_y ~ N(0,I).
    _key_inv, key_prop, _key_fwd, _key_acc = jax.random.split(key, 4)
    expected_y = jax.random.normal(key_prop, shape=(dim,))

    assert bool(jnp.allclose(state1.position, expected_y, atol=1e-3, rtol=1e-3))
    assert float(jnp.abs(state1.log_prob - log_prob(expected_y))) < 1e-6


def flow_state_cfg():
    # Minimal training config values; only needed to satisfy FlowTrainState construction.
    from flowmh.config import FlowTrainingConfig

    return FlowTrainingConfig(
        learning_rate=1e-3, weight_decay=1e-4, gradient_clip=1.0, sigma_min=1e-4
    )


class _LinearVF:
    @staticmethod
    def apply(_params: object, x: jax.Array, _t: jax.Array, _beta: jax.Array) -> jax.Array:
        return x


def test_global_flow_step__rwmh__identity_flow__matches_manual_acceptance_decision() -> None:
    dim = 2
    beta = jnp.array(1.0, dtype=jnp.float32)
    key = jax.random.PRNGKey(7)

    base = StdNormalTarget(dim=dim)

    def log_prob(x: jax.Array) -> jax.Array:
        return base.log_prob(x)

    flow_state = create_flow_state(
        key=jax.random.PRNGKey(5),
        dim=dim,
        target_log_prob=log_prob,
        base_log_prob=base.log_prob,
        net_cfg=VectorFieldNetConfig(fourier_dim=8, hidden_x=(8,), hidden_t=(8,), hidden_xt=(8,)),
        train_cfg=flow_state_cfg(),
    )

    x0 = jnp.array([0.25, -0.5], dtype=jnp.float32)
    logp0, grad0 = jax.value_and_grad(log_prob)(x0)
    state0 = MALAState(position=x0, log_prob=logp0, grad_log_prob=grad0)

    cnf_cfg = CNFConfig(
        num_time_steps=4, rtol=1e-6, atol=1e-6, mxstep=1_000, trace_estimator="exact"
    )
    kernel_cfg = GlobalFlowKernelConfig(kind="rwmh", step_scale=None)

    state1, accepted = global_flow_step(
        key=key,
        state=state0,
        log_prob_fn=log_prob,
        base_log_prob_fn=base.log_prob,
        model=flow_state.model,  # type: ignore[arg-type]
        params=flow_state.params,
        beta=beta,
        cnf_cfg=cnf_cfg,
        cfg=kernel_cfg,
    )

    _key_inv, key_prop, _key_fwd, key_acc = jax.random.split(key, 4)
    scale = float(2.38 / jnp.sqrt(dim))
    expected_y = x0 + scale * jax.random.normal(key_prop, shape=(dim,))
    expected_log_alpha = log_prob(expected_y) - log_prob(x0)
    expected_log_u = jnp.log(jax.random.uniform(key_acc, shape=()))
    expected_accept = bool(
        expected_log_u
        < jnp.minimum(jnp.array(0.0, dtype=expected_log_alpha.dtype), expected_log_alpha)
    )

    assert bool(accepted) is expected_accept
    if expected_accept:
        assert bool(jnp.allclose(state1.position, expected_y, atol=1e-3, rtol=1e-3))
    else:
        assert bool(jnp.allclose(state1.position, x0, atol=1e-6, rtol=1e-6))


def test_global_flow_step__imh__non_identity_flow__matches_manual_acceptance_decision() -> None:
    dim = 2
    beta = jnp.array(1.0, dtype=jnp.float32)
    key = jax.random.PRNGKey(11)

    base = StdNormalTarget(dim=dim)

    def log_prob(x: jax.Array) -> jax.Array:
        return base.log_prob(x)

    x0 = jnp.array([0.15, -0.35], dtype=jnp.float32)
    logp0, grad0 = jax.value_and_grad(log_prob)(x0)
    state0 = MALAState(position=x0, log_prob=logp0, grad_log_prob=grad0)

    cnf_cfg = CNFConfig(
        num_time_steps=8, rtol=1e-6, atol=1e-6, mxstep=1_000, trace_estimator="exact"
    )
    kernel_cfg = GlobalFlowKernelConfig(kind="imh", step_scale=None)

    state1, accepted = global_flow_step(
        key=key,
        state=state0,
        log_prob_fn=log_prob,
        base_log_prob_fn=base.log_prob,
        model=_LinearVF(),  # type: ignore[arg-type]
        params=None,
        beta=beta,
        cnf_cfg=cnf_cfg,
        cfg=kernel_cfg,
    )

    key_inv, key_prop, key_fwd, key_acc = jax.random.split(key, 4)
    u_x, logdet_inv_x = cnf_inverse_and_logdet(
        model=_LinearVF(),  # type: ignore[arg-type]
        params=None,
        x1=x0,
        beta=beta,
        key=key_inv,
        cfg=cnf_cfg,
    )
    u_y = jax.random.normal(key_prop, shape=(dim,))
    y, logdet_fwd_y = cnf_forward_and_logdet(
        model=_LinearVF(),  # type: ignore[arg-type]
        params=None,
        u0=u_y,
        beta=beta,
        key=key_fwd,
        cfg=cnf_cfg,
    )
    expected_log_alpha = (log_prob(y) + base.log_prob(u_x) + logdet_inv_x) - (
        log_prob(x0) + base.log_prob(u_y) - logdet_fwd_y
    )
    expected_log_u = jnp.log(jax.random.uniform(key_acc, shape=()))
    expected_accept = bool(
        expected_log_u
        < jnp.minimum(jnp.array(0.0, dtype=expected_log_alpha.dtype), expected_log_alpha)
    )

    assert bool(accepted) is expected_accept
    if expected_accept:
        assert bool(jnp.allclose(state1.position, y, atol=1e-4, rtol=1e-4))
    else:
        assert bool(jnp.allclose(state1.position, x0, atol=1e-6, rtol=1e-6))
