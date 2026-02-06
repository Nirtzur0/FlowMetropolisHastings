from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.helpers.assertions import assert_missing_rate, assert_required_fields


pytestmark = pytest.mark.e2e


def test_cli_end_to_end__artifacts__meet_sanity_contracts(tmp_path) -> None:
    # Arrange
    repo_root = Path(__file__).resolve().parents[4]
    cfg_text = """
[target]
type = "gaussian"
dim = 2

[local_kernel]
type = "rwm"
scale = 1.0

[sampler]
num_steps = 10
warmup = 1
p_global = 0.0
device = "cpu"
inference_mode = "approx"

[experiment]
seed = 123
name = "contracts_e2e"
"""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(cfg_text, encoding="utf-8")
    out_dir = tmp_path / "runs"

    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

    # Act
    subprocess.run(
        ["python3", "-m", "diffmcmc.cli", "--config", str(cfg_path), "--output-dir", str(out_dir)],
        cwd=str(repo_root),
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Assert
    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    chain = np.load(run_dir / "chain.npy")
    assert chain.shape == (10, 2)
    assert_missing_rate(chain, max_rate=0.0, context="e2e chain.npy")

    stats = json.loads((run_dir / "stats.json").read_text(encoding="utf-8"))
    assert_required_fields(stats, ["attempts_local", "attempts_global", "total_time_sec"], context="e2e stats.json")

