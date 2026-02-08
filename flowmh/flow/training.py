from __future__ import annotations

from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training import train_state

from flowmh.config import FlowTrainingConfig, VectorFieldNetConfig
from flowmh.flow.vector_field_net import VectorFieldNet


class FlowTrainState(train_state.TrainState):
    model: nn.Module = struct.field(pytree_node=False)
    cfg: FlowTrainingConfig = struct.field(pytree_node=False)


def create_flow_state(
    *,
    key: jax.Array,
    dim: int,
    target_log_prob: Callable[[jax.Array], jax.Array],
    base_log_prob: Callable[[jax.Array], jax.Array],
    net_cfg: VectorFieldNetConfig,
    train_cfg: FlowTrainingConfig,
    fourier_random_override: jax.Array | None = None,
) -> FlowTrainState:
    def log_prob_beta(x: jax.Array, beta: jax.Array) -> jax.Array:
        return beta * target_log_prob(x) + (1.0 - beta) * base_log_prob(x)

    grad_log_prob_beta = jax.grad(log_prob_beta)

    key_fourier, key_init = jax.random.split(key)
    fourier_random = (
        jnp.asarray(fourier_random_override)
        if fourier_random_override is not None
        else net_cfg.fourier_std * jax.random.normal(key_fourier, shape=(net_cfg.fourier_dim,))
    )
    model = VectorFieldNet(
        fourier_random=fourier_random, grad_log_prob_beta=grad_log_prob_beta, cfg=net_cfg
    )
    params = model.init(
        key_init,
        jnp.zeros((dim,), dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32),
        jnp.array(1.0, dtype=jnp.float32),
    )

    tx = optax.adamw(train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    tx = optax.chain(optax.clip_by_global_norm(train_cfg.gradient_clip), tx)

    return FlowTrainState.create(
        apply_fn=model.apply, params=params, tx=tx, model=model, cfg=train_cfg
    )


def flow_matching_loss(
    *,
    state: FlowTrainState,
    key: jax.Array,
    samples_x1: jax.Array,  # [N, dim]
    beta: jax.Array,
) -> jax.Array:
    """Conditional flow matching loss using the OT conditional path from the paper."""
    n, dim = samples_x1.shape
    key_t, key_ref = jax.random.split(key)
    t = jax.random.uniform(key_t, shape=(n, 1), minval=0.0, maxval=1.0)

    # Reference samples x0 ~ p0, with OT-like variance schedule.
    ref = jax.random.normal(key_ref, shape=(n, dim))
    s = 1.0 - (1.0 - state.cfg.sigma_min) * t  # [N,1]
    x_t = t * samples_x1 + s * ref

    # Target vector field for this path (Lipman et al. / paper).
    v_target = samples_x1 - (1.0 - state.cfg.sigma_min) * ref

    def v_theta(x: jax.Array, t_scalar: jax.Array) -> jax.Array:
        out = state.model.apply(state.params, x, t_scalar, beta)
        return jnp.asarray(out)

    v_pred = jax.vmap(v_theta)(x_t, t.reshape((n,)))
    return jnp.mean(jnp.sum((v_pred - v_target) ** 2, axis=-1))


def train_flow_one_step(
    *,
    state: FlowTrainState,
    key: jax.Array,
    samples_x1: jax.Array,
    beta: jax.Array,
) -> tuple[FlowTrainState, jax.Array]:
    def loss_for_params(params: object) -> jax.Array:
        return flow_matching_loss(
            state=state.replace(params=params), key=key, samples_x1=samples_x1, beta=beta
        )

    grad_fn = jax.value_and_grad(loss_for_params)
    loss, grads = grad_fn(state.params)
    state2 = state.apply_gradients(grads=grads)
    return state2, loss
