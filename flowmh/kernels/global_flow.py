from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from flowmh.config import CNFConfig, GlobalFlowKernelConfig
from flowmh.flow.cnf import cnf_forward_and_logdet, cnf_inverse_and_logdet
from flowmh.flow.vector_field_net import VectorFieldNet
from flowmh.kernels.mala import MALAState


def global_flow_step(
    *,
    key: jax.Array,
    state: MALAState,
    log_prob_fn: Callable[[jax.Array], jax.Array],  # (x: [d]) -> scalar
    base_log_prob_fn: Callable[[jax.Array], jax.Array],  # (u: [d]) -> scalar
    model: VectorFieldNet,
    params: object,
    beta: jax.Array,
    cnf_cfg: CNFConfig,
    cfg: GlobalFlowKernelConfig,
) -> tuple[MALAState, jax.Array]:
    """One global (flow-informed) MH step.

    Returns (new_state, accepted_bool).
    """
    dim = state.position.shape[0]
    scale = cfg.step_scale if cfg.step_scale is not None else float(2.38 / jnp.sqrt(dim))
    key_inv, key_prop, key_fwd, key_acc = jax.random.split(key, 4)

    u_x, logdet_inv_x = cnf_inverse_and_logdet(
        model=model, params=params, x1=state.position, beta=beta, key=key_inv, cfg=cnf_cfg
    )

    if cfg.kind == "rwmh":
        u_y = u_x + scale * jax.random.normal(key_prop, shape=(dim,))
        y, logdet_fwd_y = cnf_forward_and_logdet(
            model=model, params=params, u0=u_y, beta=beta, key=key_fwd, cfg=cnf_cfg
        )

        logp_y, grad_y = jax.value_and_grad(log_prob_fn)(y)

        # Target in reference space is the pullback:
        #   log pi_u(u) = log pi(phi(u)) + log|det J_phi(u)|.
        # We avoid an extra forward logdet on u_x via logdet_fwd_x = -logdet_inv_x.
        logdet_fwd_x = -logdet_inv_x
        log_alpha = (logp_y + logdet_fwd_y) - (state.log_prob + logdet_fwd_x)

    elif cfg.kind == "imh":
        u_y = jax.random.normal(key_prop, shape=(dim,))
        y, logdet_fwd_y = cnf_forward_and_logdet(
            model=model, params=params, u0=u_y, beta=beta, key=key_fwd, cfg=cnf_cfg
        )

        logp_y, grad_y = jax.value_and_grad(log_prob_fn)(y)

        # q(y|x) = p0(u_y) * |det J_inv(y)|, with y = phi(u_y) => log|det J_inv(y)| = -log|det J_phi(u_y)|.
        log_q_y_given_x = base_log_prob_fn(u_y) - logdet_fwd_y
        log_q_x_given_y = base_log_prob_fn(u_x) + logdet_inv_x
        log_alpha = (logp_y + log_q_x_given_y) - (state.log_prob + log_q_y_given_x)
    else:
        raise ValueError(f"Unknown global kernel kind: {cfg.kind}")

    log_u = jnp.log(jax.random.uniform(key_acc, shape=()))
    accept = log_u < jnp.minimum(jnp.array(0.0, dtype=log_alpha.dtype), log_alpha)

    new_state = jax.lax.cond(
        accept,
        lambda _: MALAState(position=y, log_prob=logp_y, grad_log_prob=grad_y),
        lambda _: state,
        operand=None,
    )
    return new_state, accept
