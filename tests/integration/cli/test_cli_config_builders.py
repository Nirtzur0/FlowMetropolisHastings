from __future__ import annotations

import json

import pytest
import torch

from diffmcmc.cli import _build_local_kernel, _build_target, _load_config


pytestmark = pytest.mark.integration


def test_load_config__toml_and_json__both_load(tmp_path) -> None:
    # Arrange
    toml_text = """
[target]
type = "gaussian"
dim = 1
"""
    json_obj = {"target": {"type": "gaussian", "dim": 1}}

    toml_path = tmp_path / "cfg.toml"
    toml_path.write_text(toml_text, encoding="utf-8")
    json_path = tmp_path / "cfg.json"
    json_path.write_text(json.dumps(json_obj), encoding="utf-8")

    # Act
    cfg_toml = _load_config(str(toml_path))
    cfg_json = _load_config(str(json_path))

    # Assert
    assert cfg_toml["target"]["type"] == "gaussian"
    assert int(cfg_toml["target"]["dim"]) == 1
    assert cfg_json["target"]["type"] == "gaussian"
    assert int(cfg_json["target"]["dim"]) == 1


def test_build_target__gaussian__returns_callable_and_dim() -> None:
    # Arrange
    cfg = {"target": {"type": "gaussian", "dim": 2}}

    # Act
    log_prob_fn, dim = _build_target(cfg)

    # Assert
    assert dim == 2
    x = torch.zeros(3, 2)
    lp = log_prob_fn(x)
    assert lp.shape == (3,)


def test_build_local_kernel__rwm_and_mala__constructs() -> None:
    # Arrange / Act
    rwm = _build_local_kernel({"local_kernel": {"type": "rwm", "scale": 0.5}})
    mala = _build_local_kernel({"local_kernel": {"type": "mala", "step_size": 0.1}})

    # Assert
    assert getattr(rwm, "scale", None) == 0.5
    assert getattr(mala, "step_size", None) == 0.1
