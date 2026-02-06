from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.e2e


def test_diffmcmc_cli_module__gaussian_config__exits_zero_and_writes_run_dir(tmp_path) -> None:
    # Arrange
    repo_root = Path(__file__).resolve().parents[4]
    cfg_text = """
[target]
type = "gaussian"
dim = 1

[local_kernel]
type = "rwm"
scale = 1.0

[sampler]
num_steps = 6
warmup = 0
p_global = 0.0
device = "cpu"
inference_mode = "approx"

[experiment]
seed = 123
name = "e2e"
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
    assert (run_dirs[0] / "chain.npy").exists()
    assert (run_dirs[0] / "stats.json").exists()

