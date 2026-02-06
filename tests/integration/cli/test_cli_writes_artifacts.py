from __future__ import annotations

import json

import numpy as np
import pytest

from diffmcmc import cli


pytestmark = pytest.mark.integration


def test_cli_main__gaussian_config__writes_expected_artifacts(tmp_path, monkeypatch) -> None:
    # Arrange
    cfg_text = """
[target]
type = "gaussian"
dim = 1

[local_kernel]
type = "rwm"
scale = 1.0

[sampler]
num_steps = 10
warmup = 2
p_global = 0.0
device = "cpu"
inference_mode = "approx"

[experiment]
seed = 123
name = "pytest"
"""
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(cfg_text, encoding="utf-8")

    out_dir = tmp_path / "runs"
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(
        "sys.argv",
        ["diffmcmc-run", "--config", str(cfg_path), "--output-dir", str(out_dir)],
    )

    # Act
    cli.main()

    # Assert
    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    config_json = run_dir / "config.json"
    stats_json = run_dir / "stats.json"
    chain_npy = run_dir / "chain.npy"
    assert config_json.exists()
    assert stats_json.exists()
    assert chain_npy.exists()

    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert "attempts_local" in stats
    assert "attempts_global" in stats

    chain = np.load(chain_npy)
    assert chain.shape == (10, 1)
    assert np.isfinite(chain).all()

