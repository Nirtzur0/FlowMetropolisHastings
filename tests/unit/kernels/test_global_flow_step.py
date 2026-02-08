import jax
import jax.numpy as jnp
import pytest

from flowmh.config import CNFConfig, GlobalFlowKernelConfig, VectorFieldNetConfig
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
