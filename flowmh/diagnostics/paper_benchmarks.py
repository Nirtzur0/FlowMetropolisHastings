from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from flowmh import MFMConfig, RunConfig, run_mala, run_mfm
from flowmh.config import (
    CNFConfig,
    ESSTemperingConfig,
    FlowTrainingConfig,
    GlobalFlowKernelConfig,
    MALAConfig,
    VectorFieldNetConfig,
)
from flowmh.diagnostics.ksd import ksd_imq_u_stat
from flowmh.diagnostics.mmd import mmd_rbf
from flowmh.targets.mixture import DiagGaussianMixtureTarget, make_4_mode_mixture
from flowmh.targets.paper import (
    AllenCahnFieldTarget,
    make_16_mode_mixture,
    make_allen_cahn_target,
    make_lgcp_pines_target,
)

BenchmarkName = Literal["mixture_4", "mixture_16", "allen_cahn", "lgcp_pines"]
SamplerName = Literal["mala", "mfm"]


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    benchmark: str
    sampler: str
    seed: int
    n_steps: int
    n_chains: int
    burn_in: int
    mean_log_prob: float
    wall_seconds: float
    ksd: float | None = None
    mmd: float | None = None
    mode_count: int | None = None
    mode_coverage_ratio: float | None = None
    occupancy_entropy: float | None = None
    sign_coverage: int | None = None
    positive_fraction: float | None = None
    negative_fraction: float | None = None
    mean_abs_magnetization: float | None = None
    final_beta: float | None = None
    mean_local_accept_rate: float | None = None
    mean_global_accept_rate: float | None = None
    acceptance_rate: float | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def _batch_log_prob_fn(single_log_prob_fn: Any) -> Any:
    return lambda batch: jax.vmap(single_log_prob_fn)(batch)


def _flatten_burned_samples(samples: jax.Array, burn_in: int) -> jax.Array:
    return samples[burn_in:].reshape((-1, samples.shape[-1]))


def _nanmean(values: jax.Array) -> float:
    arr = np.asarray(jax.device_get(values), dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return float("nan")
    return float(arr[finite].mean())


def _mode_metrics(samples: jax.Array, target: DiagGaussianMixtureTarget) -> dict[str, float]:
    diff = samples[:, None, :] - target.modes[None, :, :]
    sq_dist = jnp.sum(diff * diff, axis=-1)
    assignments = jnp.argmin(sq_dist, axis=-1)
    counts = np.bincount(np.asarray(assignments), minlength=target.modes.shape[0]).astype(
        np.float64
    )
    probs = counts / counts.sum()
    support = probs[probs > 0]
    entropy = float(-(support * np.log(support)).sum()) if support.size else 0.0
    return {
        "mode_count": float((counts > 0).sum()),
        "mode_coverage_ratio": float((counts > 0).sum() / target.modes.shape[0]),
        "occupancy_entropy": entropy,
    }


def _allen_cahn_metrics(samples: jax.Array, target: AllenCahnFieldTarget) -> dict[str, float]:
    mags = jax.vmap(target.magnetization)(samples)
    positive = np.asarray(mags > 0.2, dtype=np.int32)
    negative = np.asarray(mags < -0.2, dtype=np.int32)
    sign_coverage = int(positive.any()) + int(negative.any())
    return {
        "sign_coverage": float(sign_coverage),
        "positive_fraction": float(positive.mean()),
        "negative_fraction": float(negative.mean()),
        "mean_abs_magnetization": float(np.abs(np.asarray(mags)).mean()),
    }


def _build_target(benchmark: BenchmarkName) -> tuple[Any, int]:
    if benchmark == "mixture_4":
        target = make_4_mode_mixture()
        return target, target.dim
    if benchmark == "mixture_16":
        target = make_16_mode_mixture()
        return target, target.dim
    if benchmark == "allen_cahn":
        target = make_allen_cahn_target()
        return target, target.dim
    if benchmark == "lgcp_pines":
        target = make_lgcp_pines_target()
        return target, target.dim
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def make_initial_positions(
    *,
    benchmark: BenchmarkName,
    target: Any,
    key: jax.Array,
    n_chains: int,
    dim: int,
) -> jax.Array:
    if benchmark == "allen_cahn":
        return jax.random.uniform(key, shape=(n_chains, dim), minval=-1.0, maxval=1.0)
    if benchmark == "lgcp_pines":
        noise = jax.random.normal(key, shape=(n_chains, dim))
        return target.mu_zero + noise @ target.cholesky_gram.T
    return jax.random.normal(key, shape=(n_chains, dim))


def run_benchmark(
    *,
    benchmark: BenchmarkName,
    sampler: SamplerName,
    seed: int,
    n_steps: int,
    n_chains: int,
    burn_frac: float = 0.5,
    local_step_size: float = 0.1,
    kq: int = 9,
    enable_tempering: bool = True,
    ess_frac: float = 0.95,
    global_kernel_kind: Literal["rwmh", "imh"] = "rwmh",
    flow_hidden_width: int = 128,
    fourier_dim: int = 128,
    trace_estimator: Literal["hutchinson", "exact"] = "hutchinson",
    hutchinson_samples: int = 1,
    num_time_steps: int = 2,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
) -> BenchmarkRun:
    target, dim = _build_target(benchmark)
    key = jax.random.PRNGKey(seed)
    key_init, key_run, key_ref = jax.random.split(key, 3)
    init_positions = make_initial_positions(
        benchmark=benchmark,
        target=target,
        key=key_init,
        n_chains=n_chains,
        dim=dim,
    )
    burn_in = max(1, int(n_steps * burn_frac))

    start = time.perf_counter()
    if sampler == "mfm":
        cfg = MFMConfig(
            n_steps=n_steps,
            n_chains=n_chains,
            dim=dim,
            kq=kq,
            local_step_size=local_step_size,
            enable_tempering=enable_tempering,
            tempering=ESSTemperingConfig(ess_frac=ess_frac),
            flow_net=VectorFieldNetConfig(
                fourier_dim=fourier_dim,
                hidden_x=(flow_hidden_width, flow_hidden_width),
                hidden_t=(flow_hidden_width, flow_hidden_width),
                hidden_xt=(flow_hidden_width, flow_hidden_width),
            ),
            flow_train=FlowTrainingConfig(
                learning_rate=learning_rate,
                weight_decay=weight_decay,
            ),
            cnf=CNFConfig(
                num_time_steps=num_time_steps,
                trace_estimator=trace_estimator,
                hutchinson_samples=hutchinson_samples,
            ),
            global_kernel=GlobalFlowKernelConfig(kind=global_kernel_kind),
            checkpoint_dir=None,
            checkpoint_every=0,
        )
        out = run_mfm(
            key=key_run,
            target_log_prob=target.log_prob,
            cfg=cfg,
            init_positions=init_positions,
        )
        samples = out.samples
        final_beta = float(out.betas[-1])
        mean_local_accept_rate = _nanmean(out.local_accept_rate)
        mean_global_accept_rate = _nanmean(out.global_accept_rate)
        acceptance_rate = None
    else:
        cfg = RunConfig(
            n_steps=n_steps,
            n_chains=n_chains,
            mala=MALAConfig(step_size=local_step_size),
        )
        out = run_mala(
            key=key_run,
            init_positions=init_positions,
            log_prob_fn=_batch_log_prob_fn(target.log_prob),
            cfg=cfg,
        )
        samples = out.samples
        final_beta = None
        mean_local_accept_rate = None
        mean_global_accept_rate = None
        acceptance_rate = float(out.acceptance_rate)
    wall_seconds = time.perf_counter() - start

    xs = _flatten_burned_samples(samples, burn_in)
    mean_log_prob = float(jax.vmap(target.log_prob)(xs).mean())
    ksd = float(ksd_imq_u_stat(xs, target.log_prob))

    mmd: float | None = None
    mode_count: int | None = None
    mode_coverage_ratio: float | None = None
    occupancy_entropy: float | None = None
    sign_coverage: int | None = None
    positive_fraction: float | None = None
    negative_fraction: float | None = None
    mean_abs_magnetization: float | None = None

    if isinstance(target, DiagGaussianMixtureTarget):
        ref = jax.vmap(target.sample)(jax.random.split(key_ref, xs.shape[0]))
        mmd = float(mmd_rbf(xs, ref, sigma2=1.0))
        mode_metrics = _mode_metrics(xs, target)
        mode_count = int(mode_metrics["mode_count"])
        mode_coverage_ratio = mode_metrics["mode_coverage_ratio"]
        occupancy_entropy = mode_metrics["occupancy_entropy"]
    elif isinstance(target, AllenCahnFieldTarget):
        allen_cahn_metrics = _allen_cahn_metrics(xs, target)
        sign_coverage = int(allen_cahn_metrics["sign_coverage"])
        positive_fraction = allen_cahn_metrics["positive_fraction"]
        negative_fraction = allen_cahn_metrics["negative_fraction"]
        mean_abs_magnetization = allen_cahn_metrics["mean_abs_magnetization"]

    return BenchmarkRun(
        benchmark=benchmark,
        sampler=sampler,
        seed=seed,
        n_steps=n_steps,
        n_chains=n_chains,
        burn_in=burn_in,
        mean_log_prob=mean_log_prob,
        wall_seconds=wall_seconds,
        ksd=ksd,
        mmd=mmd,
        mode_count=mode_count,
        mode_coverage_ratio=mode_coverage_ratio,
        occupancy_entropy=occupancy_entropy,
        sign_coverage=sign_coverage,
        positive_fraction=positive_fraction,
        negative_fraction=negative_fraction,
        mean_abs_magnetization=mean_abs_magnetization,
        final_beta=final_beta,
        mean_local_accept_rate=mean_local_accept_rate,
        mean_global_accept_rate=mean_global_accept_rate,
        acceptance_rate=acceptance_rate,
    )


def write_runs_json(path: str | Path, runs: list[BenchmarkRun]) -> None:
    payload = [asdict(run) for run in runs]
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
