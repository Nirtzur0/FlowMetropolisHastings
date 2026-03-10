from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from flowmh.checkpointing.pickle_ckpt import load_pickle_checkpoint, save_pickle_checkpoint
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


def test_mfm_checkpoint_resume__missing_fourier_fallback__deterministic(tmp_path: Path) -> None:
    key = jax.random.PRNGKey(0)
    dim = 2
    n_chains = 6
    n_steps = 10
    log_prob = make_gaussian_log_prob_single(dim=dim)
    ckpt_dir = tmp_path / "ckpt"
    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=2,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_every=5,
    )

    _ = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)
    ckpt_path = ckpt_dir / "mfm_step_000005.pkl"
    assert ckpt_path.exists()

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    payload = envelope["payload"]
    assert isinstance(payload, dict)
    payload_missing_fourier = dict(payload)
    removed = payload_missing_fourier.pop("flow_fourier_random", None)
    assert removed is not None

    migrated_envelope = dict(envelope)
    migrated_envelope["payload"] = payload_missing_fourier
    migrated_path = ckpt_path.with_name("mfm_step_000005_missing_fourier.pkl")
    save_pickle_checkpoint(migrated_path, migrated_envelope)

    resumed_a = run_mfm(
        key=jax.random.PRNGKey(111),
        target_log_prob=log_prob,
        cfg=cfg,
        resume_from=str(migrated_path),
    )
    resumed_b = run_mfm(
        key=jax.random.PRNGKey(222),
        target_log_prob=log_prob,
        cfg=cfg,
        resume_from=str(migrated_path),
    )

    assert jnp.array_equal(resumed_a.samples, resumed_b.samples)
    assert jnp.array_equal(resumed_a.betas, resumed_b.betas)
    assert jnp.array_equal(resumed_a.flow_losses, resumed_b.flow_losses)


def test_mfm_checkpoint_resume__terminal_checkpoint__returns_empty_result(
    tmp_path: Path,
) -> None:
    key = jax.random.PRNGKey(0)
    dim = 2
    n_chains = 6
    n_steps = 4
    log_prob = make_gaussian_log_prob_single(dim=dim)
    ckpt_dir = tmp_path / "ckpt"
    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=2,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_every=n_steps,
    )

    _ = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)
    terminal_ckpt = ckpt_dir / f"mfm_step_{n_steps:06d}.pkl"
    assert terminal_ckpt.exists()

    resumed = run_mfm(
        key=jax.random.PRNGKey(1),
        target_log_prob=log_prob,
        cfg=cfg,
        resume_from=str(terminal_ckpt),
    )

    assert resumed.samples.shape == (0, n_chains, dim)
    assert resumed.betas.shape == (0,)
    assert resumed.flow_losses.shape == (0,)
    assert resumed.local_accept_rate.shape == (0,)
    assert resumed.global_accept_rate.shape == (0,)


def test_mfm_checkpoint_resume__checkpoint_step_beyond_configured_n_steps__raises(
    tmp_path: Path,
) -> None:
    key = jax.random.PRNGKey(0)
    dim = 2
    n_chains = 4
    n_steps = 3
    log_prob = make_gaussian_log_prob_single(dim=dim)
    ckpt_dir = tmp_path / "ckpt"
    cfg = make_mfm_cfg(
        n_steps=n_steps,
        n_chains=n_chains,
        dim=dim,
        kq=1,
        local_step_size=0.1,
        enable_tempering=False,
        checkpoint_dir=str(ckpt_dir),
        checkpoint_every=n_steps,
    )

    _ = run_mfm(key=key, target_log_prob=log_prob, cfg=cfg)
    ckpt_path = ckpt_dir / f"mfm_step_{n_steps:06d}.pkl"
    assert ckpt_path.exists()

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    payload = envelope["payload"]
    assert isinstance(payload, dict)

    out_of_range_envelope = dict(envelope)
    out_of_range_payload = dict(payload)
    out_of_range_payload["step"] = n_steps + 1
    out_of_range_envelope["payload"] = out_of_range_payload
    out_of_range_path = ckpt_path.with_name("mfm_step_out_of_range.pkl")
    save_pickle_checkpoint(out_of_range_path, out_of_range_envelope)

    with pytest.raises(ValueError, match="exceeds configured n_steps"):
        run_mfm(
            key=jax.random.PRNGKey(9),
            target_log_prob=log_prob,
            cfg=cfg,
            resume_from=str(out_of_range_path),
        )
