from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from flowmh.checkpointing.pickle_ckpt import (
    build_mfm_checkpoint_envelope,
    extract_mfm_checkpoint_payload,
    load_pickle_checkpoint,
    save_pickle_checkpoint,
)
from flowmh.config import MFMConfig
from flowmh.flow.training import FlowTrainState, create_flow_state, train_flow_one_step
from flowmh.kernels.global_flow import global_flow_step
from flowmh.kernels.mala import MALAState, mala_step
from flowmh.targets.annealed import AnnealedTarget
from flowmh.targets.toy import StdNormalTarget
from flowmh.tempering.ess import next_beta_from_ess


@dataclass(frozen=True, slots=True)
class MFMCheckpoint:
    step: int
    key: Any
    beta: Any
    chain_position: Any
    chain_log_prob: Any
    chain_grad_log_prob: Any
    flow_params: Any
    flow_opt_state: Any
    flow_fourier_random: Any


@dataclass(frozen=True, slots=True)
class MFMResult:
    samples: jax.Array  # [n_steps, n_chains, dim]
    betas: jax.Array  # [n_steps]
    flow_losses: jax.Array  # [n_steps]
    local_accept_rate: jax.Array  # [n_steps]
    global_accept_rate: jax.Array  # [n_steps]


MFM_CHECKPOINT_REQUIRED_FIELDS: tuple[str, ...] = (
    "step",
    "key",
    "beta",
    "chain_position",
    "chain_log_prob",
    "chain_grad_log_prob",
    "flow_params",
    "flow_opt_state",
    "flow_fourier_random",
)


def _validate_checkpoint_step(raw_step: Any) -> int:
    if isinstance(raw_step, bool):
        raise ValueError("checkpoint step must be an integer scalar")
    if isinstance(raw_step, int):
        if raw_step < 1:
            raise ValueError("checkpoint step must be >= 1")
        return raw_step
    try:
        arr = jnp.asarray(raw_step)
    except Exception as exc:  # pragma: no cover - defensive guard
        raise ValueError("checkpoint step must be an integer scalar") from exc
    if arr.shape != ():
        raise ValueError("checkpoint step must be an integer scalar")
    if arr.dtype.kind not in ("i", "u"):
        raise ValueError("checkpoint step must be an integer scalar")
    step = int(arr)
    if step < 1:
        raise ValueError("checkpoint step must be >= 1")
    return step


def _coerce_flow_fourier_random_override(raw_value: Any) -> jax.Array | None:
    if raw_value is None:
        return None
    return jnp.asarray(raw_value)


def _fallback_flow_fourier_random_from_checkpoint_key(
    *, key_loop: jax.Array, cfg: MFMConfig
) -> jax.Array:
    """Derive deterministic Fourier randomness from checkpoint key state."""
    key_fourier, _ = jax.random.split(jnp.asarray(key_loop))
    return cfg.flow_net.fourier_std * jax.random.normal(
        key_fourier, shape=(cfg.flow_net.fourier_dim,)
    )


def _resolve_flow_fourier_random_override(
    *, raw_value: Any, key_loop: jax.Array, cfg: MFMConfig
) -> jax.Array:
    override = _coerce_flow_fourier_random_override(raw_value)
    if override is not None:
        return override
    return _fallback_flow_fourier_random_from_checkpoint_key(key_loop=key_loop, cfg=cfg)


def _validate_cfg(cfg: MFMConfig) -> None:
    if cfg.n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if cfg.n_chains < 1:
        raise ValueError("n_chains must be >= 1")
    if cfg.dim < 1:
        raise ValueError("dim must be >= 1")
    if cfg.kq < 0:
        raise ValueError("kq must be >= 0")
    if cfg.local_step_size <= 0:
        raise ValueError("local_step_size must be > 0")
    if cfg.checkpoint_every < 0:
        raise ValueError("checkpoint_every must be >= 0")


def _empty_mfm_result(*, chain: MALAState, beta: jax.Array) -> MFMResult:
    """Return an explicit empty run result when no steps remain after resume."""
    return MFMResult(
        samples=jnp.empty((0, *chain.position.shape), dtype=chain.position.dtype),
        betas=jnp.empty((0,), dtype=jnp.asarray(beta).dtype),
        flow_losses=jnp.empty((0,), dtype=jnp.float32),
        local_accept_rate=jnp.empty((0,), dtype=jnp.float32),
        global_accept_rate=jnp.empty((0,), dtype=jnp.float32),
    )


def _checkpoint_path(checkpoint_dir: str, step: int) -> Path:
    return Path(checkpoint_dir) / f"mfm_step_{step:06d}.pkl"


def init_mfm(
    *,
    key: jax.Array,
    target_log_prob: Callable[[jax.Array], jax.Array],  # (x: [d]) -> scalar
    cfg: MFMConfig,
    init_positions: jax.Array | None = None,
    resume_from: str | None = None,
) -> tuple[jax.Array, jax.Array, MALAState, FlowTrainState, AnnealedTarget, StdNormalTarget, int]:
    """Initialize (or resume) an MFM run.

    Returns: (key_loop, beta, chain_state, flow_state, annealed, base, start_step)
    """
    _validate_cfg(cfg)

    base = StdNormalTarget(dim=cfg.dim)
    annealed = AnnealedTarget(target_log_prob=target_log_prob, base_log_prob=base.log_prob)

    if resume_from is not None:
        raw_ckpt = load_pickle_checkpoint(resume_from)
        # Migration-aware normalization keeps legacy/v1 behavior stable while
        # providing a single hook point for future checkpoint schema upgrades.
        ckpt_payload = extract_mfm_checkpoint_payload(raw_ckpt)
        missing = [name for name in MFM_CHECKPOINT_REQUIRED_FIELDS if name not in ckpt_payload]
        if missing:
            missing_str = ", ".join(missing)
            raise ValueError(
                f"checkpoint payload is missing required field(s): {missing_str}. "
                "Checkpoint may be corrupted or from an incompatible runtime."
            )
        ckpt_model = MFMCheckpoint(
            **{name: ckpt_payload[name] for name in MFM_CHECKPOINT_REQUIRED_FIELDS}
        )

        key_loop = jnp.asarray(ckpt_model.key)
        beta = jnp.asarray(ckpt_model.beta)

        chain = MALAState(
            position=jnp.asarray(ckpt_model.chain_position),
            log_prob=jnp.asarray(ckpt_model.chain_log_prob),
            grad_log_prob=jnp.asarray(ckpt_model.chain_grad_log_prob),
        )

        flow_fourier_random_override = _resolve_flow_fourier_random_override(
            raw_value=ckpt_model.flow_fourier_random,
            key_loop=key_loop,
            cfg=cfg,
        )
        flow_state = create_flow_state(
            key=key_loop,
            dim=cfg.dim,
            target_log_prob=target_log_prob,
            base_log_prob=base.log_prob,
            net_cfg=cfg.flow_net,
            train_cfg=cfg.flow_train,
            fourier_random_override=flow_fourier_random_override,
        )
        flow_params = jax.tree_util.tree_map(jnp.asarray, ckpt_model.flow_params)
        flow_opt_state = jax.tree_util.tree_map(jnp.asarray, ckpt_model.flow_opt_state)
        flow_state = flow_state.replace(params=flow_params, opt_state=flow_opt_state)

        checkpoint_step = _validate_checkpoint_step(ckpt_model.step)
        return key_loop, beta, chain, flow_state, annealed, base, checkpoint_step + 1

    key_init, key_flow, key_loop = jax.random.split(key, 3)

    flow_state = create_flow_state(
        key=key_flow,
        dim=cfg.dim,
        target_log_prob=target_log_prob,
        base_log_prob=base.log_prob,
        net_cfg=cfg.flow_net,
        train_cfg=cfg.flow_train,
    )

    if init_positions is None:
        keys = jax.random.split(key_init, cfg.n_chains)
        init_positions = jax.vmap(lambda k: jax.random.normal(k, shape=(cfg.dim,)))(keys)
    if init_positions.shape != (cfg.n_chains, cfg.dim):
        raise ValueError(f"init_positions must be ({cfg.n_chains},{cfg.dim})")

    beta = (
        jnp.array(0.0, dtype=jnp.float32)
        if cfg.enable_tempering
        else jnp.array(1.0, dtype=jnp.float32)
    )

    def log_prob_beta_single(x: jax.Array) -> jax.Array:
        return annealed.log_prob_beta(x, beta)

    logp0, grad0 = jax.vmap(jax.value_and_grad(log_prob_beta_single))(init_positions)
    chain = MALAState(position=init_positions, log_prob=logp0, grad_log_prob=grad0)

    return key_loop, beta, chain, flow_state, annealed, base, 1


def mfm_one_step(
    *,
    key_loop: jax.Array,
    step: int,
    beta: jax.Array,
    chain: MALAState,
    flow_state: FlowTrainState,
    annealed: AnnealedTarget,
    base: StdNormalTarget,
    cfg: MFMConfig,
) -> tuple[jax.Array, jax.Array, MALAState, FlowTrainState, jax.Array, jax.Array, jax.Array]:
    """Execute a single iteration of Algorithm 1 (sample + flow update)."""
    key_loop, key_step, key_train = jax.random.split(key_loop, 3)

    if cfg.enable_tempering and bool(beta < 1.0):
        log_ratio = jax.vmap(annealed.log_ratio)(chain.position)
        beta = next_beta_from_ess(beta_prev=beta, log_ratio=log_ratio, cfg=cfg.tempering)

    def log_prob_beta_single(x: jax.Array) -> jax.Array:
        return annealed.log_prob_beta(x, beta)

    do_global = (step % (cfg.kq + 1)) == 0

    if do_global:
        keys = jax.random.split(key_step, cfg.n_chains)

        def one(k: jax.Array, st: MALAState) -> tuple[MALAState, jax.Array]:
            return global_flow_step(
                key=k,
                state=st,
                log_prob_fn=log_prob_beta_single,
                base_log_prob_fn=base.log_prob,
                model=flow_state.model,  # type: ignore[arg-type]
                params=flow_state.params,
                beta=beta,
                cnf_cfg=cfg.cnf,
                cfg=cfg.global_kernel,
            )

        new_chain, accepted = jax.vmap(one)(keys, chain)
        chain = new_chain
        global_acc = accepted.astype(jnp.float32).mean()
        local_acc = jnp.array(jnp.nan, dtype=jnp.float32)
    else:
        keys = jax.random.split(key_step, cfg.n_chains)

        def one(k: jax.Array, st: MALAState) -> tuple[MALAState, jax.Array]:
            st2, info = mala_step(k, st, log_prob_beta_single, cfg.local_step_size)
            return st2, info.is_accepted.astype(jnp.float32)

        new_chain, accepted = jax.vmap(one)(keys, chain)
        chain = new_chain
        local_acc = accepted.mean()
        global_acc = jnp.array(jnp.nan, dtype=jnp.float32)

    flow_state, loss = train_flow_one_step(
        state=flow_state, key=key_train, samples_x1=chain.position, beta=beta
    )
    return key_loop, beta, chain, flow_state, loss, local_acc, global_acc


def save_mfm_checkpoint(
    *,
    checkpoint_dir: str,
    step: int,
    key_loop: jax.Array,
    beta: jax.Array,
    chain: MALAState,
    flow_state: FlowTrainState,
) -> None:
    ckpt = MFMCheckpoint(
        step=step,
        key=jax.device_get(key_loop),
        beta=jax.device_get(beta),
        chain_position=jax.device_get(chain.position),
        chain_log_prob=jax.device_get(chain.log_prob),
        chain_grad_log_prob=jax.device_get(chain.grad_log_prob),
        flow_params=jax.device_get(flow_state.params),
        flow_opt_state=jax.device_get(flow_state.opt_state),
        flow_fourier_random=jax.device_get(flow_state.model.fourier_random),
    )
    save_pickle_checkpoint(
        _checkpoint_path(checkpoint_dir, step),
        build_mfm_checkpoint_envelope(ckpt),
    )


def run_mfm(
    *,
    key: jax.Array,
    target_log_prob: Callable[[jax.Array], jax.Array],
    cfg: MFMConfig,
    init_positions: jax.Array | None = None,
    resume_from: str | None = None,
) -> MFMResult:
    key_loop, beta, chain, flow_state, annealed, base, start_step = init_mfm(
        key=key,
        target_log_prob=target_log_prob,
        cfg=cfg,
        init_positions=init_positions,
        resume_from=resume_from,
    )

    if start_step > cfg.n_steps + 1:
        checkpoint_step = start_step - 1
        raise ValueError(
            "checkpoint step "
            f"{checkpoint_step} exceeds configured n_steps={cfg.n_steps}; "
            "increase n_steps or resume from an earlier checkpoint."
        )
    if start_step == cfg.n_steps + 1:
        return _empty_mfm_result(chain=chain, beta=beta)

    samples_out: list[jax.Array] = []
    betas_out: list[jax.Array] = []
    flow_losses: list[jax.Array] = []
    local_accs: list[jax.Array] = []
    global_accs: list[jax.Array] = []

    for step in range(start_step, cfg.n_steps + 1):
        key_loop, beta, chain, flow_state, loss, local_acc, global_acc = mfm_one_step(
            key_loop=key_loop,
            step=step,
            beta=beta,
            chain=chain,
            flow_state=flow_state,
            annealed=annealed,
            base=base,
            cfg=cfg,
        )

        samples_out.append(chain.position)
        betas_out.append(beta)
        flow_losses.append(loss)
        local_accs.append(local_acc)
        global_accs.append(global_acc)

        if (
            cfg.checkpoint_dir is not None
            and cfg.checkpoint_every > 0
            and (step % cfg.checkpoint_every) == 0
        ):
            save_mfm_checkpoint(
                checkpoint_dir=cfg.checkpoint_dir,
                step=step,
                key_loop=key_loop,
                beta=beta,
                chain=chain,
                flow_state=flow_state,
            )

    return MFMResult(
        samples=jnp.stack(samples_out, axis=0),
        betas=jnp.stack(betas_out, axis=0),
        flow_losses=jnp.stack(flow_losses, axis=0),
        local_accept_rate=jnp.stack(local_accs, axis=0),
        global_accept_rate=jnp.stack(global_accs, axis=0),
    )
