from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import jax
import numpy as np
from pydantic import ValidationError

from flowmh import MFMConfig, run_mfm
from flowmh.artifacts import CLIRunConfig, RunArtifactConfig, write_run_artifacts
from flowmh.config import ESSTemperingConfig, GlobalFlowKernelConfig
from flowmh.targets.mixture import make_4_mode_mixture
from flowmh.targets.toy import StdNormalTarget


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="flowmh", description="FlowMH command-line interface.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run MFM using a JSON config and export artifacts.")
    run.add_argument("--config", type=Path, required=True, help="Path to JSON config file.")

    return parser.parse_args(argv)


def _load_cli_config(path: Path) -> CLIRunConfig:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {path}: {exc}") from exc
    return CLIRunConfig.model_validate(payload)


def _resolve_target(kind: str, *, dim: int | None) -> tuple[Callable[[jax.Array], jax.Array], int]:
    if kind == "std_normal":
        if dim is None:
            raise ValueError("target.dim must be set for 'std_normal'")
        target = StdNormalTarget(dim=dim)
        return target.log_prob, target.dim

    if kind == "mixture_4":
        target = make_4_mode_mixture()
        return target.log_prob, target.dim

    raise ValueError(f"Unsupported target kind: {kind}")


def _nanmean(values: jax.Array) -> float:
    arr = np.asarray(jax.device_get(values), dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return float("nan")
    return float(arr[finite].mean())


def run_from_config(config: CLIRunConfig) -> int:
    log_prob_fn, resolved_dim = _resolve_target(config.target.kind, dim=config.target.dim)
    checkpoint_dir = (
        str(Path(config.output_dir) / "checkpoints") if config.mfm.checkpoint_every > 0 else None
    )

    mfm_cfg = MFMConfig(
        n_steps=config.mfm.n_steps,
        n_chains=config.mfm.n_chains,
        dim=resolved_dim,
        kq=config.mfm.kq,
        local_step_size=config.mfm.local_step_size,
        enable_tempering=config.mfm.enable_tempering,
        tempering=ESSTemperingConfig(
            ess_frac=config.mfm.ess_frac,
            max_bisect_iter=config.mfm.max_bisect_iter,
        ),
        global_kernel=GlobalFlowKernelConfig(kind=config.mfm.global_kernel_kind),
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=config.mfm.checkpoint_every,
    )

    result = run_mfm(
        key=jax.random.PRNGKey(config.seed),
        target_log_prob=log_prob_fn,
        cfg=mfm_cfg,
    )

    artifact_config = RunArtifactConfig(
        seed=config.seed,
        output_dir=config.output_dir,
        target=config.target,
        mfm=config.mfm,
        resolved_target_dim=resolved_dim,
        checkpoint_dir=checkpoint_dir,
    )
    paths = write_run_artifacts(config=artifact_config, result=result)

    print("FlowMH run completed.")
    print(f"Artifacts written under: {Path(config.output_dir)}")
    print(f"  - {paths.config_json.name}")
    print(f"  - {paths.metrics_jsonl.name}")
    print(f"  - {paths.samples_npz.name}")
    print(f"final beta: {float(jax.device_get(result.betas[-1])):.6f}")
    print(f"mean local accept rate: {_nanmean(result.local_accept_rate):.4f}")
    print(f"mean global accept rate: {_nanmean(result.global_accept_rate):.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.command != "run":
        print(f"Unsupported command: {args.command}", file=sys.stderr)
        return 2

    try:
        config = _load_cli_config(args.config)
    except (OSError, ValueError, ValidationError) as exc:
        print(f"CLI configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        return run_from_config(config)
    except Exception as exc:
        print(f"Run failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
