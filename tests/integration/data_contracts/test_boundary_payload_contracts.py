from __future__ import annotations

import json

import numpy as np
import pytest

from diffmcmc import cli
from tests.helpers.assertions import assert_required_fields, assert_missing_rate


pytestmark = pytest.mark.integration


def test_cli_artifacts__after_run__json_and_npy_payloads_meet_contract(tmp_path, monkeypatch) -> None:
    # Arrange
    cfg_text = """
[target]
type = "gaussian"
dim = 2

[local_kernel]
type = "rwm"
scale = 1.0

[sampler]
num_steps = 8
warmup = 2
p_global = 0.0
device = "cpu"
inference_mode = "approx"

[experiment]
seed = 123
name = "contracts"
"""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(cfg_text, encoding="utf-8")
    out_dir = tmp_path / "runs"
    monkeypatch.setattr("sys.argv", ["diffmcmc-run", "--config", str(cfg_path), "--output-dir", str(out_dir)])

    # Act
    cli.main()

    # Assert
    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    assert_required_fields(
        stats,
        ["accept_local", "accept_global", "attempts_local", "attempts_global", "total_time_sec", "ess_min"],
        context="stats.json schema",
    )

    chain = np.load(run_dir / "chain.npy")
    assert chain.shape == (8, 2)
    assert_missing_rate(chain, max_rate=0.0, context="chain.npy")

