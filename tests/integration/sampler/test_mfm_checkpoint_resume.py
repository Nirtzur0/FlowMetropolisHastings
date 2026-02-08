from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from flowmh.sampler.mfm_sampler import run_mfm
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_mfm_checkpoint_resume__matches_continuation(tmp_path: Path) -> None:
    # Arrange
    key = jax.random.PRNGKey(0)
    dim = 2
    n_chains = 8
    n_steps = 12
    log_prob = make_gaussian_log_prob_single(dim=dim)
    ckpt_dir = tmp_path / "ckpt"
    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=3,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_every=6,
        ess_frac=0.9,
        max_bisect_iter=10,
    )

    # Act
    out_full = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)

    # Assert (checkpoint exists)
    ckpt_path = ckpt_dir / "mfm_step_000006.pkl"
    assert ckpt_path.exists()

    # Act (resume)
    out_resumed = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg, resume_from=str(ckpt_path))

    # Assert (equivalence)
    # Resumed run starts at step 7, so it should match the tail of the full run.
    assert jnp.array_equal(out_full.samples[6:], out_resumed.samples)
    assert jnp.array_equal(out_full.betas[6:], out_resumed.betas)
