from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, cast

MFM_CHECKPOINT_KIND = "flowmh.mfm_checkpoint"
MFM_CHECKPOINT_SCHEMA_VERSION = "v1"
MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION = "legacy_raw_payload"
MFMCheckpointPayloadMigrator = Callable[[dict[str, Any]], Any]
MFM_CHECKPOINT_FLOW_FOURIER_RANDOM_FIELD = "flow_fourier_random"


def _default_payload_migrator(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize built-in payload variants while preserving existing fields."""
    normalized = dict(payload)
    # Legacy payloads may predate explicit Fourier-random persistence.
    normalized.setdefault(MFM_CHECKPOINT_FLOW_FOURIER_RANDOM_FIELD, None)
    return normalized


MFM_CHECKPOINT_PAYLOAD_MIGRATORS: dict[str, MFMCheckpointPayloadMigrator] = {
    MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION: _default_payload_migrator,
    MFM_CHECKPOINT_SCHEMA_VERSION: _default_payload_migrator,
}


def _validate_schema_version_key(schema_version: object) -> str:
    if not isinstance(schema_version, str):
        raise TypeError(
            f"checkpoint schema_version key must be a string, got {type(schema_version).__name__}."
        )
    if not schema_version:
        raise ValueError("checkpoint schema_version key must be non-empty.")
    if schema_version != schema_version.strip():
        raise ValueError(
            "checkpoint schema_version key must not include leading/trailing whitespace."
        )
    return schema_version


def supported_mfm_checkpoint_schema_versions(*, include_legacy: bool = False) -> tuple[str, ...]:
    """Return registered schema versions recognized by checkpoint normalization."""
    versions = sorted(MFM_CHECKPOINT_PAYLOAD_MIGRATORS)
    if not include_legacy:
        versions = [v for v in versions if v != MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION]
    return tuple(versions)


def register_mfm_checkpoint_payload_migrator(
    schema_version: object,
    migrator: object,
    *,
    overwrite: bool = False,
) -> None:
    """Register a payload migrator for a checkpoint schema version."""
    key = _validate_schema_version_key(schema_version)
    if not callable(migrator):
        raise TypeError(
            "checkpoint migrator must be callable, "
            f"got {type(migrator).__name__} for schema_version '{key}'."
        )
    migrator_fn = cast(MFMCheckpointPayloadMigrator, migrator)
    if key in MFM_CHECKPOINT_PAYLOAD_MIGRATORS and not overwrite:
        raise ValueError(
            "checkpoint migrator already registered for schema_version "
            f"'{key}'; pass overwrite=True to replace it."
        )
    MFM_CHECKPOINT_PAYLOAD_MIGRATORS[key] = migrator_fn


def build_mfm_checkpoint_envelope(payload: Any) -> dict[str, Any]:
    """Build a version-tagged checkpoint envelope for MFM payloads."""
    if is_dataclass(payload) and not isinstance(payload, type):
        payload = asdict(payload)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint payload must be a mapping/dict")
    return {
        "kind": MFM_CHECKPOINT_KIND,
        "schema_version": MFM_CHECKPOINT_SCHEMA_VERSION,
        "payload": payload,
    }


def normalize_mfm_checkpoint_payload(
    *, schema_version: str, payload: dict[str, Any]
) -> dict[str, Any]:
    """Normalize a checkpoint payload via schema-version migration hooks."""
    migrator = MFM_CHECKPOINT_PAYLOAD_MIGRATORS.get(schema_version)
    if migrator is None:
        supported = ", ".join(
            f"'{version}'" for version in supported_mfm_checkpoint_schema_versions()
        )
        raise ValueError(
            "checkpoint schema_version "
            f"'{schema_version}' is not supported; supported: {supported}."
        )

    normalized = migrator(payload)
    if not isinstance(normalized, dict):
        raise TypeError(
            "checkpoint migration must return a dict payload; "
            f"got {type(normalized).__name__} for schema_version '{schema_version}'."
        )
    return normalized


def extract_mfm_checkpoint_payload(raw: Any) -> dict[str, Any]:
    """Extract a checkpoint payload from envelope or legacy raw dict.

    Supported forms:
    - New: {"kind": ..., "schema_version": ..., "payload": {...}}
    - Legacy: raw payload dict without envelope markers.
    - Migration hooks: schema-version specific normalization can be added by
      registering a migrator via ``register_mfm_checkpoint_payload_migrator(...)``.
    """
    if not isinstance(raw, dict):
        raise TypeError(
            f"checkpoint payload must be a dict, got {type(raw).__name__}; "
            "ensure the checkpoint file is a valid FlowMH checkpoint."
        )

    has_envelope_markers = any(field in raw for field in ("kind", "schema_version", "payload"))
    if not has_envelope_markers:
        # Backward-compatible read for pre-envelope checkpoint files.
        return normalize_mfm_checkpoint_payload(
            schema_version=MFM_CHECKPOINT_LEGACY_SCHEMA_VERSION,
            payload=raw,
        )

    missing_fields = [field for field in ("kind", "schema_version", "payload") if field not in raw]
    if missing_fields:
        missing = ", ".join(missing_fields)
        raise ValueError(
            f"checkpoint envelope is invalid: missing required field(s): {missing}. "
            "Expected fields: kind, schema_version, payload."
        )

    kind = raw["kind"]
    if kind != MFM_CHECKPOINT_KIND:
        raise ValueError(
            f"checkpoint kind '{kind}' is not supported; expected '{MFM_CHECKPOINT_KIND}'."
        )

    schema_version = raw["schema_version"]
    if not isinstance(schema_version, str):
        schema_version = str(schema_version)

    payload = raw["payload"]
    if not isinstance(payload, dict):
        raise TypeError(
            f"checkpoint envelope field 'payload' must be a dict, got {type(payload).__name__}."
        )
    return normalize_mfm_checkpoint_payload(schema_version=schema_version, payload=payload)


def save_pickle_checkpoint(path: str | Path, payload: Any) -> None:
    """Save a checkpoint using pickle.

    Notes:
    - Intended for local use and tests.
    - Do not load untrusted pickle files.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload) and not isinstance(payload, type):
        payload = asdict(payload)
    p.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def load_pickle_checkpoint(path: str | Path) -> Any:
    p = Path(path)
    return pickle.loads(p.read_bytes())
