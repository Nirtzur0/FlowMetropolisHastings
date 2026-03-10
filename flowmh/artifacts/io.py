from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np

from flowmh.artifacts.schemas import MetricRecord, RunArtifactConfig
from flowmh.sampler.mfm_sampler import MFMResult

_REQUIRED_SAMPLE_KEYS = (
    "samples",
    "betas",
    "flow_losses",
    "local_accept_rate",
    "global_accept_rate",
)


@dataclass(frozen=True, slots=True)
class RunArtifactPaths:
    config_json: Path
    metrics_jsonl: Path
    samples_npz: Path


def _to_float_or_none(value: Any) -> float | None:
    scalar = float(value)
    if math.isnan(scalar):
        return None
    return scalar


def _result_shape(result: MFMResult) -> tuple[int, int, int]:
    if result.samples.ndim != 3:
        raise ValueError("MFMResult.samples must be rank-3 [n_steps, n_chains, dim]")
    n_steps, n_chains, dim = result.samples.shape
    return int(n_steps), int(n_chains), int(dim)


def build_metric_records(result: MFMResult) -> list[MetricRecord]:
    n_steps, _, _ = _result_shape(result)

    betas = np.asarray(jax.device_get(result.betas), dtype=float)
    flow_losses = np.asarray(jax.device_get(result.flow_losses), dtype=float)
    local_accept = np.asarray(jax.device_get(result.local_accept_rate), dtype=float)
    global_accept = np.asarray(jax.device_get(result.global_accept_rate), dtype=float)

    if betas.shape != (n_steps,):
        raise ValueError(f"Expected betas shape ({n_steps},), got {betas.shape}")
    if flow_losses.shape != (n_steps,):
        raise ValueError(f"Expected flow_losses shape ({n_steps},), got {flow_losses.shape}")
    if local_accept.shape != (n_steps,):
        raise ValueError(f"Expected local_accept_rate shape ({n_steps},), got {local_accept.shape}")
    if global_accept.shape != (n_steps,):
        raise ValueError(
            f"Expected global_accept_rate shape ({n_steps},), got {global_accept.shape}"
        )

    records: list[MetricRecord] = []
    for step in range(1, n_steps + 1):
        records.append(
            MetricRecord(
                step=step,
                beta=float(betas[step - 1]),
                flow_loss=float(flow_losses[step - 1]),
                local_accept_rate=_to_float_or_none(local_accept[step - 1]),
                global_accept_rate=_to_float_or_none(global_accept[step - 1]),
            )
        )
    return records


def write_metrics_jsonl(path: str | Path, records: list[MetricRecord]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json())
            f.write("\n")
    return p


def load_metrics_jsonl(path: str | Path) -> list[MetricRecord]:
    p = Path(path)
    records: list[MetricRecord] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(MetricRecord.model_validate_json(line))
    return records


def write_config_json(path: str | Path, config: RunArtifactConfig) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = config.model_dump(mode="json")
    p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _ = RunArtifactConfig.model_validate_json(p.read_text(encoding="utf-8"))
    return p


def write_samples_npz(path: str | Path, result: MFMResult) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        samples=np.asarray(jax.device_get(result.samples)),
        betas=np.asarray(jax.device_get(result.betas)),
        flow_losses=np.asarray(jax.device_get(result.flow_losses)),
        local_accept_rate=np.asarray(jax.device_get(result.local_accept_rate)),
        global_accept_rate=np.asarray(jax.device_get(result.global_accept_rate)),
    )
    return p


def validate_samples_archive(path: str | Path, *, n_steps: int, n_chains: int, dim: int) -> None:
    p = Path(path)
    with np.load(p) as archive:
        names = set(archive.files)
        missing = [name for name in _REQUIRED_SAMPLE_KEYS if name not in names]
        if missing:
            raise ValueError(f"Missing required sample archive keys: {missing}")

        samples = np.asarray(archive["samples"])
        betas = np.asarray(archive["betas"])
        flow_losses = np.asarray(archive["flow_losses"])
        local_accept = np.asarray(archive["local_accept_rate"])
        global_accept = np.asarray(archive["global_accept_rate"])

    expected_samples_shape = (n_steps, n_chains, dim)
    if samples.shape != expected_samples_shape:
        raise ValueError(f"Expected samples shape {expected_samples_shape}, got {samples.shape}")
    if betas.shape != (n_steps,):
        raise ValueError(f"Expected betas shape ({n_steps},), got {betas.shape}")
    if flow_losses.shape != (n_steps,):
        raise ValueError(f"Expected flow_losses shape ({n_steps},), got {flow_losses.shape}")
    if local_accept.shape != (n_steps,):
        raise ValueError(f"Expected local_accept_rate shape ({n_steps},), got {local_accept.shape}")
    if global_accept.shape != (n_steps,):
        raise ValueError(
            f"Expected global_accept_rate shape ({n_steps},), got {global_accept.shape}"
        )


def write_run_artifacts(*, config: RunArtifactConfig, result: MFMResult) -> RunArtifactPaths:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_steps, n_chains, dim = _result_shape(result)

    config_json = write_config_json(output_dir / "config.json", config)
    metrics = build_metric_records(result)
    metrics_jsonl = write_metrics_jsonl(output_dir / "metrics.jsonl", metrics)
    samples_npz = write_samples_npz(output_dir / "samples.npz", result)

    _ = load_metrics_jsonl(metrics_jsonl)
    validate_samples_archive(samples_npz, n_steps=n_steps, n_chains=n_chains, dim=dim)

    return RunArtifactPaths(
        config_json=config_json,
        metrics_jsonl=metrics_jsonl,
        samples_npz=samples_npz,
    )
