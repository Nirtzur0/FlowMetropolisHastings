from __future__ import annotations

import json

import numpy as np
import pytest

from diffmcmc import cli
from tests.helpers.assertions import assert_in_range


pytestmark = pytest.mark.integration


def test_persisted_chain_and_stats__after_cli_run__are_readable_and_coherent(tmp_path, monkeypatch) -> None:
    # Arrange
    num_steps = 12
    dim = 1
    cfg_text = f"""
[target]
type = "gaussian"
dim = {dim}

[local_kernel]
type = "rwm"
scale = 1.0

[sampler]
num_steps = {num_steps}
warmup = 0
p_global = 0.0
device = "cpu"
inference_mode = "approx"

[experiment]
seed = 123
name = "persistence"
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
    chain = np.load(run_dir / "chain.npy")

    assert chain.shape == (num_steps, dim)
    assert np.isfinite(chain).all()

    # Basic coherence: attempts must be non-negative and sum to total steps (no warmup).
    assert_in_range(stats["attempts_local"], min=0, context="attempts_local")
    assert_in_range(stats["attempts_global"], min=0, context="attempts_global")
    assert stats["attempts_local"] + stats["attempts_global"] == num_steps

