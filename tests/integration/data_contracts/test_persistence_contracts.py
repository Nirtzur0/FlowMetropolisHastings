from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from flowmh.checkpointing.pickle_ckpt import (
    MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION,
    MFM_CHECKPOINT_PAYLOAD_MIGRATORS,
    MFM_CHECKPOINT_SCHEMA_VERSION,
    load_pickle_checkpoint,
    register_mfm_checkpoint_payload_migrator,
    save_pickle_checkpoint,
)
from flowmh.sampler.mfm_sampler import init_mfm, run_mfm
from tests.helpers.factories import make_gaussian_log_prob_single, make_mfm_cfg

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _create_checkpoint_for_resume(tmp_path: Path):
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
    return ckpt_path, cfg, target


def test_resume_from_checkpoint__start_step_advances(tmp_path: Path) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    _key_loop, _beta, _chain, _flow_state, _annealed, _base, start_step = init_mfm(
        key=jax.random.PRNGKey(123),
        target_log_prob=target,
        cfg=cfg,
        resume_from=str(ckpt_path),
    )
    assert start_step == 2


@pytest.mark.parametrize(
    ("bad_step", "match"),
    [
        (1.5, "integer scalar"),
        ([1, 2], "integer scalar"),
        (True, "integer scalar"),
        (-1, ">= 1"),
    ],
)
def test_resume_from_checkpoint__invalid_step_payload__raises(
    tmp_path: Path, bad_step: object, match: str
) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    payload = envelope["payload"]
    assert isinstance(payload, dict)

    bad_payload = dict(payload)
    bad_payload["step"] = bad_step
    bad_envelope = dict(envelope)
    bad_envelope["payload"] = bad_payload
    bad_path = ckpt_path.with_name("mfm_step_000001_bad_step.pkl")
    save_pickle_checkpoint(bad_path, bad_envelope)

    with pytest.raises(ValueError, match=match):
        _ = init_mfm(
            key=jax.random.PRNGKey(123),
            target_log_prob=target,
            cfg=cfg,
            resume_from=str(bad_path),
        )


def test_resume_from_checkpoint__v1_payload_missing_flow_fourier_random__migrates(
    tmp_path: Path,
) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    payload = envelope["payload"]
    assert isinstance(payload, dict)

    v1_payload_missing_fourier = dict(payload)
    removed = v1_payload_missing_fourier.pop("flow_fourier_random", None)
    assert removed is not None

    migrated_envelope = dict(envelope)
    migrated_envelope["payload"] = v1_payload_missing_fourier
    migrated_path = ckpt_path.with_name("mfm_step_000001_v1_missing_fourier.pkl")
    save_pickle_checkpoint(migrated_path, migrated_envelope)

    _key_loop, _beta, _chain, flow_state, _annealed, _base, start_step = init_mfm(
        key=jax.random.PRNGKey(9),
        target_log_prob=target,
        cfg=cfg,
        resume_from=str(migrated_path),
    )
    assert start_step == 2
    assert flow_state.model.fourier_random.shape == (cfg.flow_net.fourier_dim,)

    (
        _key_loop_b,
        _beta_b,
        _chain_b,
        flow_state_b,
        _annealed_b,
        _base_b,
        start_step_b,
    ) = init_mfm(
        key=jax.random.PRNGKey(999),
        target_log_prob=target,
        cfg=cfg,
        resume_from=str(migrated_path),
    )
    assert start_step_b == 2
    assert jnp.array_equal(flow_state.model.fourier_random, flow_state_b.model.fourier_random)


def test_resume_from_checkpoint__legacy_payload_missing_flow_fourier_random__migrates(
    tmp_path: Path,
) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    payload = envelope["payload"]
    assert isinstance(payload, dict)

    legacy_payload_missing_fourier = dict(payload)
    removed = legacy_payload_missing_fourier.pop("flow_fourier_random", None)
    assert removed is not None

    legacy_migrated_path = ckpt_path.with_name("mfm_step_000001_legacy_missing_fourier.pkl")
    save_pickle_checkpoint(legacy_migrated_path, legacy_payload_missing_fourier)

    _key_loop, _beta, _chain, flow_state, _annealed, _base, start_step = init_mfm(
        key=jax.random.PRNGKey(10),
        target_log_prob=target,
        cfg=cfg,
        resume_from=str(legacy_migrated_path),
    )
    assert start_step == 2
    assert flow_state.model.fourier_random.shape == (cfg.flow_net.fourier_dim,)

    (
        _key_loop_b,
        _beta_b,
        _chain_b,
        flow_state_b,
        _annealed_b,
        _base_b,
        start_step_b,
    ) = init_mfm(
        key=jax.random.PRNGKey(1001),
        target_log_prob=target,
        cfg=cfg,
        resume_from=str(legacy_migrated_path),
    )
    assert start_step_b == 2
    assert jnp.array_equal(flow_state.model.fourier_random, flow_state_b.model.fourier_random)


def test_resume_from_checkpoint__missing_non_migrated_required_field__raises(
    tmp_path: Path,
) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    payload = envelope["payload"]
    assert isinstance(payload, dict)

    legacy_payload_missing_required = dict(payload)
    removed = legacy_payload_missing_required.pop("flow_params", None)
    assert removed is not None

    invalid_path = ckpt_path.with_name("mfm_step_000001_legacy_missing_flow_params.pkl")
    save_pickle_checkpoint(invalid_path, legacy_payload_missing_required)

    with pytest.raises(ValueError, match="flow_params"):
        _ = init_mfm(
            key=jax.random.PRNGKey(11),
            target_log_prob=target,
            cfg=cfg,
            resume_from=str(invalid_path),
        )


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


def test_resume_from_checkpoint__unsupported_schema_version__raises(tmp_path: Path) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    envelope["schema_version"] = "v2"
    bad_ckpt_path = ckpt_path.with_name("mfm_step_000001_bad.pkl")
    save_pickle_checkpoint(bad_ckpt_path, envelope)

    with pytest.raises(ValueError, match="schema_version"):
        _ = run_mfm(
            key=jax.random.PRNGKey(1),
            target_log_prob=target,
            cfg=cfg,
            resume_from=str(bad_ckpt_path),
        )


def test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload(
    tmp_path: Path,
) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    def _override_v1(payload: dict[str, object]) -> dict[str, object]:
        migrated = dict(payload)
        migrated["step"] = 7
        return migrated

    original = MFM_CHECKPOINT_PAYLOAD_MIGRATORS[MFM_CHECKPOINT_SCHEMA_VERSION]
    register_mfm_checkpoint_payload_migrator(
        MFM_CHECKPOINT_SCHEMA_VERSION,
        _override_v1,
        overwrite=True,
    )
    try:
        _key_loop, _beta, _chain, _flow_state, _annealed, _base, start_step = init_mfm(
            key=jax.random.PRNGKey(123),
            target_log_prob=target,
            cfg=cfg,
            resume_from=str(ckpt_path),
        )
        assert start_step == 8
    finally:
        register_mfm_checkpoint_payload_migrator(
            MFM_CHECKPOINT_SCHEMA_VERSION,
            original,
            overwrite=True,
        )


def test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload(
    tmp_path: Path,
) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    legacy_payload = envelope["payload"]
    assert isinstance(legacy_payload, dict)
    legacy_ckpt_path = ckpt_path.with_name("mfm_step_000001_legacy.pkl")
    save_pickle_checkpoint(legacy_ckpt_path, legacy_payload)

    def _override_legacy(payload: dict[str, object]) -> dict[str, object]:
        migrated = dict(payload)
        migrated["step"] = 11
        return migrated

    original = MFM_CHECKPOINT_PAYLOAD_MIGRATORS[MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION]
    register_mfm_checkpoint_payload_migrator(
        MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION,
        _override_legacy,
        overwrite=True,
    )
    try:
        _key_loop, _beta, _chain, _flow_state, _annealed, _base, start_step = init_mfm(
            key=jax.random.PRNGKey(123),
            target_log_prob=target,
            cfg=cfg,
            resume_from=str(legacy_ckpt_path),
        )
        assert start_step == 12
    finally:
        register_mfm_checkpoint_payload_migrator(
            MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION,
            original,
            overwrite=True,
        )


def test_resume_from_checkpoint__invalid_migrator_output__raises(tmp_path: Path) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    def _invalid_migrator(payload: dict[str, object]) -> object:
        del payload
        return ["bad-payload-type"]

    original = MFM_CHECKPOINT_PAYLOAD_MIGRATORS[MFM_CHECKPOINT_SCHEMA_VERSION]
    register_mfm_checkpoint_payload_migrator(
        MFM_CHECKPOINT_SCHEMA_VERSION,
        _invalid_migrator,
        overwrite=True,
    )
    try:
        with pytest.raises(TypeError, match="must return a dict payload"):
            _ = init_mfm(
                key=jax.random.PRNGKey(123),
                target_log_prob=target,
                cfg=cfg,
                resume_from=str(ckpt_path),
            )
    finally:
        register_mfm_checkpoint_payload_migrator(
            MFM_CHECKPOINT_SCHEMA_VERSION,
            original,
            overwrite=True,
        )


def test_register_migrator__new_schema_version__controls_normalized_payload(tmp_path: Path) -> None:
    ckpt_path, cfg, target = _create_checkpoint_for_resume(tmp_path)

    envelope = load_pickle_checkpoint(ckpt_path)
    assert isinstance(envelope, dict)
    custom_version = "v1_custom_registration"
    envelope["schema_version"] = custom_version
    custom_ckpt_path = ckpt_path.with_name("mfm_step_000001_custom_registration.pkl")
    save_pickle_checkpoint(custom_ckpt_path, envelope)

    def _custom_migrator(payload: dict[str, object]) -> dict[str, object]:
        migrated = dict(payload)
        migrated["step"] = 19
        return migrated

    register_mfm_checkpoint_payload_migrator(custom_version, _custom_migrator)
    try:
        _key_loop, _beta, _chain, _flow_state, _annealed, _base, start_step = init_mfm(
            key=jax.random.PRNGKey(123),
            target_log_prob=target,
            cfg=cfg,
            resume_from=str(custom_ckpt_path),
        )
        assert start_step == 20
    finally:
        MFM_CHECKPOINT_PAYLOAD_MIGRATORS.pop(custom_version, None)


def test_register_migrator__duplicate_without_overwrite__raises() -> None:
    def _override_v1(payload: dict[str, object]) -> dict[str, object]:
        return dict(payload)

    with pytest.raises(ValueError, match="already registered"):
        register_mfm_checkpoint_payload_migrator(
            MFM_CHECKPOINT_SCHEMA_VERSION,
            _override_v1,
        )


@pytest.mark.parametrize(
    ("schema_version", "match"),
    [
        ("", "non-empty"),
        (" v2", "leading/trailing whitespace"),
    ],
)
def test_register_migrator__invalid_schema_version__raises(schema_version: str, match: str) -> None:
    def _noop(payload: dict[str, object]) -> dict[str, object]:
        return payload

    with pytest.raises(ValueError, match=match):
        register_mfm_checkpoint_payload_migrator(schema_version, _noop)


def test_register_migrator__non_string_schema_version__raises() -> None:
    def _noop(payload: dict[str, object]) -> dict[str, object]:
        return payload

    with pytest.raises(TypeError, match="must be a string"):
        register_mfm_checkpoint_payload_migrator(1, _noop)  # type: ignore[arg-type]


def test_register_migrator__non_callable__raises() -> None:
    with pytest.raises(TypeError, match="must be callable"):
        register_mfm_checkpoint_payload_migrator(
            "v2_non_callable_test",
            "not-callable",  # type: ignore[arg-type]
        )
