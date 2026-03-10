from __future__ import annotations

import pytest
from pydantic import ValidationError

from flowmh.artifacts.schemas import CLIRunConfig, MetricRecord, RunArtifactConfig

pytestmark = pytest.mark.unit


def _run_artifact_payload() -> dict[str, object]:
    return {
        "schema_version": "v1",
        "seed": 0,
        "output_dir": "out",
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
        "resolved_target_dim": 2,
        "checkpoint_dir": None,
    }


def test_cli_run_config__std_normal_without_dim__fails_validation() -> None:
    payload = {
        "seed": 0,
        "output_dir": "out",
        "target": {"kind": "std_normal"},
        "mfm": {
            "n_steps": 3,
            "n_chains": 4,
            "kq": 1,
            "local_step_size": 0.1,
        },
    }

    with pytest.raises(ValidationError):
        _ = CLIRunConfig.model_validate(payload)


def test_metric_record__accept_rate_out_of_range__fails_validation() -> None:
    with pytest.raises(ValidationError):
        _ = MetricRecord(
            step=1,
            beta=0.5,
            flow_loss=1.0,
            local_accept_rate=1.2,
            global_accept_rate=None,
        )


def test_run_artifact_config__unknown_schema_version__fails_validation() -> None:
    payload = _run_artifact_payload()
    payload["schema_version"] = "v2"

    with pytest.raises(ValidationError):
        _ = RunArtifactConfig.model_validate(payload)


def test_run_artifact_config__additive_top_level_field__is_ignored() -> None:
    payload = _run_artifact_payload()
    payload["future_field"] = {"enabled": True}

    cfg = RunArtifactConfig.model_validate(payload)
    dumped = cfg.model_dump(mode="json")

    assert "future_field" not in dumped
    assert dumped["schema_version"] == "v1"


def test_run_artifact_config__additive_nested_fields__are_ignored() -> None:
    payload = _run_artifact_payload()
    target = payload["target"]
    mfm = payload["mfm"]
    assert isinstance(target, dict)
    assert isinstance(mfm, dict)
    target["future_target_field"] = "new-target-metadata"
    mfm["future_kernel_knob"] = 0.5

    cfg = RunArtifactConfig.model_validate(payload)
    dumped = cfg.model_dump(mode="json")

    assert "future_target_field" not in dumped["target"]
    assert "future_kernel_knob" not in dumped["mfm"]
    assert dumped["target"]["kind"] == "std_normal"
    assert dumped["mfm"]["global_kernel_kind"] == "rwmh"


def test_metric_record__additive_field__is_ignored() -> None:
    payload = {
        "step": 1,
        "beta": 0.7,
        "flow_loss": 1.0,
        "local_accept_rate": 0.5,
        "global_accept_rate": None,
        "effective_sample_size": 123.0,
    }

    record = MetricRecord.model_validate(payload)
    dumped = record.model_dump(mode="json")

    assert "effective_sample_size" not in dumped
    assert dumped["beta"] == 0.7
