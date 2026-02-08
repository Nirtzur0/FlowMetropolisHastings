from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp

from flowmh.config import (
    ESSTemperingConfig,
    GlobalFlowKernelConfig,
    MALAConfig,
    MFMConfig,
    RunConfig,
)


def make_gaussian_log_prob_batch(*, dim: int) -> Callable[[jax.Array], jax.Array]:
    def log_prob(batch: jax.Array) -> jax.Array:
        # Standard normal up to constant: -0.5 ||x||^2, vectorized over leading axis.
        return -0.5 * jnp.sum(batch * batch, axis=-1)

    return log_prob


def make_gaussian_log_prob_single(*, dim: int) -> Callable[[jax.Array], jax.Array]:
    def log_prob(x: jax.Array) -> jax.Array:
        # Standard normal up to constant: -0.5 ||x||^2
        return -0.5 * jnp.dot(x, x)

    _ = dim
    return log_prob


def zeros_init_positions(*, n_chains: int, dim: int) -> jax.Array:
    return jnp.zeros((n_chains, dim))


def make_run_cfg(*, n_steps: int, n_chains: int, step_size: float) -> RunConfig:
    return RunConfig(n_steps=n_steps, n_chains=n_chains, mala=MALAConfig(step_size=step_size))


def make_mfm_cfg(
    *,
    n_steps: int,
    n_chains: int,
    dim: int,
    kq: int,
    local_step_size: float,
    enable_tempering: bool,
    ess_frac: float = 0.95,
    max_bisect_iter: int = 50,
    global_kernel_kind: Literal["rwmh", "imh"] = "rwmh",
    checkpoint_dir: str | None = None,
    checkpoint_every: int = 0,
) -> MFMConfig:
    return MFMConfig(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=kq,
        local_step_size=local_step_size,
        enable_tempering=enable_tempering,
        tempering=ESSTemperingConfig(ess_frac=ess_frac, max_bisect_iter=max_bisect_iter),
        global_kernel=GlobalFlowKernelConfig(kind=global_kernel_kind),
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
    )
