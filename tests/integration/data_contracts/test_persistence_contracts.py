from __future__ import annotations

from pathlib import Path

import jax
import pytest

from flowmh.sampler.mfm_sampler import init_mfm, run_mfm
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_resume_from_checkpoint__start_step_advances(tmp_path: Path) -> None:
    dim = 2
    n_chains = 4
    n_steps = 2
    ckpt_dir = tmp_path / "ckpt"

    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=0,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_every=1,
    )

    target = make_gaussian_log_prob_single(dim=dim)
    _ = run_mfm(key=jax.random.PRNGKey(0), target_log_prob=target, cfg=cfg)

    ckpt_path = ckpt_dir / "mfm_step_000001.pkl"
    assert ckpt_path.exists()

    _key_loop, _beta, _chain, _flow_state, _annealed, _base, start_step = init_mfm(
        key=jax.random.PRNGKey(123),
        target_log_prob=target,
        cfg=cfg,
        resume_from=str(ckpt_path),
    )
    assert start_step == 2


def test_resume_from_checkpoint__missing_file_raises(tmp_path: Path) -> None:
    dim = 2
    n_chains = 4
    cfg = make_mfm_cfg(
        n_steps=1,
        n_chains=n_chains,
        dim=dim,
        kq=0,
        local_step_size=0.1,
        enable_tempering=False,
    )

    missing = tmp_path / "nope.pkl"
    with pytest.raises(FileNotFoundError):
        _ = run_mfm(
            key=jax.random.PRNGKey(0),
            target_log_prob=make_gaussian_log_prob_single(dim=dim),
            cfg=cfg,
            resume_from=str(missing),
        )
