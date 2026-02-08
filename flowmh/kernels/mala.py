from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

# Note: positions can be arbitrary PyTrees of JAX arrays. We keep typing permissive here to
# reflect runtime behavior while still returning JAX arrays for log-prob and gradients.
LogProbFn = Callable[[Any], jax.Array]


class MALAState(NamedTuple):
    position: Any
    log_prob: jax.Array
    grad_log_prob: Any


class MALAInfo(NamedTuple):
    is_accepted: jax.Array
    log_alpha: jax.Array
    proposed_position: Any


def _mala_log_q(
    x_flat: jax.Array, y_flat: jax.Array, grad_x_flat: jax.Array, step_size: float
) -> jax.Array:
    # Constant terms cancel in the MH ratio; we only need the quadratic form.
    diff = y_flat - x_flat - step_size * grad_x_flat
    return -0.25 * jnp.dot(diff, diff) / step_size


def mala_step(
    key: jax.Array,
    state: MALAState,
    log_prob_fn: LogProbFn,
    step_size: float,
) -> tuple[MALAState, MALAInfo]:
    """One Metropolis-adjusted Langevin step with log-space acceptance.

    Supports arbitrary PyTree positions by proposing in a flattened representation.
    """
    if step_size <= 0:
        raise ValueError("step_size must be > 0")

    x_flat, unravel = ravel_pytree(state.position)
    grad_x_flat, _ = ravel_pytree(state.grad_log_prob)

    key_prop, key_acc = jax.random.split(key)
    noise = jax.random.normal(key_prop, shape=x_flat.shape)
    y_flat = x_flat + step_size * grad_x_flat + jnp.sqrt(2.0 * step_size) * noise
    y = unravel(y_flat)

    log_prob_y, grad_y = jax.value_and_grad(log_prob_fn)(y)
    grad_y_flat, _ = ravel_pytree(grad_y)

    log_q_y_given_x = _mala_log_q(x_flat, y_flat, grad_x_flat, step_size)
    log_q_x_given_y = _mala_log_q(y_flat, x_flat, grad_y_flat, step_size)
    log_alpha = (log_prob_y + log_q_x_given_y) - (state.log_prob + log_q_y_given_x)

    log_u = jnp.log(jax.random.uniform(key_acc, shape=()))
    accept = log_u < jnp.minimum(jnp.array(0.0, dtype=log_alpha.dtype), log_alpha)

    new_state = jax.lax.cond(
        accept,
        lambda _: MALAState(position=y, log_prob=log_prob_y, grad_log_prob=grad_y),
        lambda _: state,
        operand=None,
    )
    return new_state, MALAInfo(is_accepted=accept, log_alpha=log_alpha, proposed_position=y)
