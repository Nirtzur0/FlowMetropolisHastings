from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from flowmh.artifacts.io import load_metrics_jsonl, validate_samples_archive
from flowmh.artifacts.schemas import RunArtifactConfig
from flowmh.cli import main

pytestmark = [pytest.mark.e2e, pytest.mark.slow]


def _write_cli_config(path: Path, *, output_dir: Path) -> None:
    payload = {
        "seed": 0,
        "output_dir": str(output_dir),
        "target": {"kind": "std_normal", "dim": 2},
        "mfm": {
            "n_steps": 3,
            "n_chains": 4,
            "kq": 1,
            "local_step_size": 0.1,
            "enable_tempering": True,
            "ess_frac": 0.9,
            "max_bisect_iter": 20,
            "global_kernel_kind": "rwmh",
            "checkpoint_every": 0,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_cli_run__valid_config__writes_schema_validated_artifacts(tmp_path: Path) -> None:
    config_path = tmp_path / "run_config.json"
    output_dir = tmp_path / "artifacts"
    _write_cli_config(config_path, output_dir=output_dir)

    code = main(["run", "--config", str(config_path)])
    assert code == 0

    config_json = output_dir / "config.json"
    metrics_jsonl = output_dir / "metrics.jsonl"
    samples_npz = output_dir / "samples.npz"

    assert config_json.exists()
    assert metrics_jsonl.exists()
    assert samples_npz.exists()

    cfg = RunArtifactConfig.model_validate_json(config_json.read_text(encoding="utf-8"))
    assert cfg.resolved_target_dim == 2
    assert cfg.mfm.n_steps == 3
    assert cfg.mfm.n_chains == 4

    metrics = load_metrics_jsonl(metrics_jsonl)
    assert len(metrics) == 3
    assert [m.step for m in metrics] == [1, 2, 3]

    validate_samples_archive(samples_npz, n_steps=3, n_chains=4, dim=2)

    with np.load(samples_npz) as archive:
        assert archive["samples"].shape == (3, 4, 2)
        assert archive["betas"].shape == (3,)
        assert archive["flow_losses"].shape == (3,)
        assert archive["local_accept_rate"].shape == (3,)
        assert archive["global_accept_rate"].shape == (3,)


def test_cli_artifacts__additive_fields__remain_loadable(tmp_path: Path) -> None:
    config_path = tmp_path / "run_config.json"
    output_dir = tmp_path / "artifacts"
    _write_cli_config(config_path, output_dir=output_dir)

    code = main(["run", "--config", str(config_path)])
    assert code == 0

    config_json = output_dir / "config.json"
    metrics_jsonl = output_dir / "metrics.jsonl"
    samples_npz = output_dir / "samples.npz"

    config_payload = json.loads(config_json.read_text(encoding="utf-8"))
    config_payload["future_top_level"] = {"compatible": True}
    config_payload["target"]["future_target_field"] = "target-metadata"
    config_payload["mfm"]["future_kernel_knob"] = 0.5
    config_json.write_text(json.dumps(config_payload), encoding="utf-8")

    cfg = RunArtifactConfig.model_validate_json(config_json.read_text(encoding="utf-8"))
    assert cfg.schema_version == "v1"
    assert cfg.target.kind == "std_normal"

    metric_lines = []
    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        payload["effective_sample_size"] = 42.0
        metric_lines.append(json.dumps(payload))
    metrics_jsonl.write_text("\n".join(metric_lines) + "\n", encoding="utf-8")

    metrics = load_metrics_jsonl(metrics_jsonl)
    assert len(metrics) == 3
    assert [m.step for m in metrics] == [1, 2, 3]

    with np.load(samples_npz) as archive:
        samples = np.asarray(archive["samples"])
        betas = np.asarray(archive["betas"])
        flow_losses = np.asarray(archive["flow_losses"])
        local_accept_rate = np.asarray(archive["local_accept_rate"])
        global_accept_rate = np.asarray(archive["global_accept_rate"])
    np.savez_compressed(
        samples_npz,
        samples=samples,
        betas=betas,
        flow_losses=flow_losses,
        local_accept_rate=local_accept_rate,
        global_accept_rate=global_accept_rate,
        future_diag=np.asarray([1.0, 2.0, 3.0]),
    )

    validate_samples_archive(samples_npz, n_steps=3, n_chains=4, dim=2)


def test_cli_run__invalid_config__returns_non_zero(tmp_path: Path) -> None:
    config_path = tmp_path / "bad_config.json"
    config_path.write_text(
        json.dumps(
            {
                "seed": 0,
                "output_dir": str(tmp_path / "out"),
                "target": {"kind": "std_normal"},
                "mfm": {"n_steps": 3, "n_chains": 4, "kq": 1, "local_step_size": 0.1},
            }
        ),
        encoding="utf-8",
    )

    code = main(["run", "--config", str(config_path)])
    assert code == 2
