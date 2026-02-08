from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from flowmh.config import RunConfig
from flowmh.kernels.mala import MALAState, mala_step

LogProbBatchFn = Callable[[jax.Array], jax.Array]


@dataclass(frozen=True, slots=True)
class MALAResult:
    samples: jax.Array  # [n_steps, n_chains, dim]
    acceptance_rate: jax.Array  # scalar


def run_mala(
    key: jax.Array,
    init_positions: jax.Array,  # [n_chains, dim]
    log_prob_fn: LogProbBatchFn,
    cfg: RunConfig,
) -> MALAResult:
    """Run batched MALA on a vector-valued target.

    This is the MVP vertical slice (local kernel only). Global flow-informed steps are implemented
    in later milestones.
    """
    if init_positions.ndim != 2:
        raise ValueError("init_positions must be [n_chains, dim]")
    if init_positions.shape[0] != cfg.n_chains:
        raise ValueError("init_positions first dimension must equal cfg.n_chains")

    def log_prob_single(x: jax.Array) -> jax.Array:
        return log_prob_fn(x[None, :])[0]

    logp0, grad0 = jax.vmap(jax.value_and_grad(log_prob_single))(init_positions)
    state0 = MALAState(position=init_positions, log_prob=logp0, grad_log_prob=grad0)

    def one_chain_step(
        k: jax.Array, pos: jax.Array, logp: jax.Array, grad: jax.Array
    ) -> tuple[MALAState, jax.Array]:
        st = MALAState(position=pos, log_prob=logp, grad_log_prob=grad)
        st2, info = mala_step(k, st, log_prob_single, cfg.mala.step_size)
        return st2, info.is_accepted.astype(jnp.float32)

    def step_fn(
        carry: tuple[jax.Array, MALAState], _: object
    ) -> tuple[tuple[jax.Array, MALAState], tuple[jax.Array, jax.Array]]:
        step_key, st = carry
        step_key, subkey = jax.random.split(step_key)
        keys = jax.random.split(subkey, cfg.n_chains)

        new_state, accepted = jax.vmap(one_chain_step)(
            keys, st.position, st.log_prob, st.grad_log_prob
        )
        return (step_key, new_state), (new_state.position, accepted.mean())

    (_, final_state), (samples, accept_means) = jax.lax.scan(
        step_fn, init=(key, state0), xs=None, length=cfg.n_steps
    )
    _ = final_state
    return MALAResult(samples=samples, acceptance_rate=accept_means.mean())
