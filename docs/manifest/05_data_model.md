# Data Model

This model describes real data structures and persisted artifacts used by the current implementation.

## Scope and Data Stores

- Primary store type: in-memory JAX arrays and dataclass-like run state.
- Persistent store types:
  - local filesystem checkpoint files (`.pkl`)
  - local filesystem CLI artifact files (`config.json`, `metrics.jsonl`, `samples.npz`)
- No database or service-backed data store is currently implemented.

## Core Data Entities

| Entity | Kind | Producer | Consumer | Path Evidence |
| --- | --- | --- | --- | --- |
| `MALAState` | in-memory tuple | local kernel / samplers | `mala_step`, `run_mala`, `run_mfm` | `flowmh/kernels/mala.py`, `flowmh/sampler/` |
| `MFMCheckpoint` | persisted payload schema | `save_mfm_checkpoint` | `init_mfm(resume_from=...)` | `flowmh/sampler/mfm_sampler.py` |
| `MALAResult` | API output | `run_mala` | user code/tests | `flowmh/sampler/mala_sampler.py` |
| `MFMResult` | API output | `run_mfm` | user code/tests | `flowmh/sampler/mfm_sampler.py` |
| `RunArtifactConfig` | persisted JSON schema | `flowmh run` | CLI users/tests | `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py` |
| `MetricRecord` | persisted JSONL schema | `flowmh run` | CLI users/tests | `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py` |
| `samples.npz` archive payload | persisted NPZ arrays | `flowmh run` | CLI users/tests | `flowmh/artifacts/io.py` |
| `AnnealedTarget` bridge values | in-memory scalar/vector arrays | tempering + sampler | kernel acceptance / beta schedule | `flowmh/targets/annealed.py`, `flowmh/tempering/ess.py` |

## Runtime Output Schemas

### `MALAResult`

| Field | Shape | Meaning |
| --- | --- | --- |
| `samples` | `[n_steps, n_chains, dim]` | chain states per step |
| `acceptance_rate` | scalar | global acceptance ratio mean |

### `MFMResult`

| Field | Shape | Meaning |
| --- | --- | --- |
| `samples` | `[n_steps, n_chains, dim]` | chain states per step |
| `betas` | `[n_steps]` | tempering schedule value per step |
| `flow_losses` | `[n_steps]` | flow-matching training loss per step |
| `local_accept_rate` | `[n_steps]` | local kernel accept ratio (`NaN` on global steps) |
| `global_accept_rate` | `[n_steps]` | global kernel accept ratio (`NaN` on local steps) |

Evidence: `flowmh/sampler/mala_sampler.py`, `flowmh/sampler/mfm_sampler.py`, `tests/e2e/data_contracts/test_end_to_end_output_sanity.py`.

## CLI Artifact Schemas (Persisted)

### `config.json`

- Schema: `RunArtifactConfig`
- Key fields: `schema_version`, `seed`, `output_dir`, `target`, `mfm`, `resolved_target_dim`, `checkpoint_dir`

### `metrics.jsonl`

- Schema: one `MetricRecord` JSON object per line
- Key fields: `step`, `beta`, `flow_loss`, `local_accept_rate`, `global_accept_rate`
- NaN acceptance values are serialized as `null`

### `samples.npz`

- Required keys: `samples`, `betas`, `flow_losses`, `local_accept_rate`, `global_accept_rate`
- Shape invariants:
  - `samples`: `[n_steps, n_chains, dim]`
  - all other keys: `[n_steps]`

Evidence: `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`.

### Compatibility posture (`v1`)

- `config.json` and `metrics.jsonl` parsing is additive-field tolerant (unknown fields ignored).
- `samples.npz` payload validation is additive-key tolerant (required keys + shapes remain mandatory).
- `config.json.schema_version` is the breaking-change gate; unknown versions are rejected.

Evidence:
- `flowmh/artifacts/schemas.py`
- `tests/unit/artifacts/test_schemas.py`
- `tests/e2e/data_contracts/test_cli_artifact_outputs.py`

## Checkpoint Schema (Persisted)

Filename pattern:
- `mfm_step_<6-digit-step>.pkl`

Envelope fields:
- `kind` (`flowmh.mfm_checkpoint`)
- `schema_version` (`v1`)
- `payload` (checkpoint state mapping)

Migration/normalization behavior:
- legacy raw payload checkpoints (pre-envelope) are normalized via legacy migration hook.
- `v1` envelope checkpoints are normalized via `v1` migration hook.
- legacy and `v1` payloads missing `flow_fourier_random` are normalized with a backfilled `None` value.
- when `flow_fourier_random` is `None`, resume deterministically derives fallback Fourier randomness from checkpoint key state.
- repeated resumes from the same migrated payload are deterministic for the fallback Fourier-random path under fixed runtime/toolchain.
- checkpoint `step` must be an integer scalar >= 1; invalid types/shapes fail fast with explicit errors.
- resuming from a checkpoint at configured terminal step (`checkpoint.step == n_steps`) returns an explicit empty result (no additional steps).
- resuming from a checkpoint beyond configured horizon (`checkpoint.step > n_steps`) fails fast with an explicit configuration mismatch error.
- missing required fields other than `flow_fourier_random` remain hard failures.
- unsupported envelope schema versions fail fast unless a schema-specific migrator is registered.
- normalization entry point: `normalize_mfm_checkpoint_payload(...)` in `flowmh/checkpointing/pickle_ckpt.py`.
- supported migration-extension path: `register_mfm_checkpoint_payload_migrator(schema_version, migrator, overwrite=False)`.
- registration rejects duplicate schema-version keys unless `overwrite=True` is set explicitly.
- registration enforces schema-version key validity and callable migrator values.

Payload fields (from `MFMCheckpoint`):
- `step`
- `key`
- `beta`
- `chain_position`
- `chain_log_prob`
- `chain_grad_log_prob`
- `flow_params`
- `flow_opt_state`
- `flow_fourier_random`

Evidence: `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py`.

## Invariants

- Result tensor shapes match config-driven dimensions and step counts.
- `betas` remain in `[0, 1]`.
- Acceptance-rate arrays remain in `[0, 1]` where finite.
- CLI metrics lines satisfy `MetricRecord` contract.
- CLI `samples.npz` contains required keys with expected shapes.
- CLI artifact consumers tolerate additive fields/keys while preserving required contract checks.
- Checkpoint resume returns continuation-equivalent tails for deterministic seeds/config.
- Terminal-step checkpoint resume returns explicit empty outputs (no stack-time failure).
- Out-of-range checkpoint step versus configured `n_steps` fails with explicit error semantics.
- Checkpoint step must be an integer scalar >= 1; invalid types/shapes fail fast before resume.
- Checkpoint envelope rejects unsupported `schema_version` values.
- Legacy pre-envelope checkpoint payload dicts remain loadable for backward compatibility.
- Checkpoint load path is migration-hook based for schema evolution while preserving current `v1`/legacy behavior, including explicit missing-`flow_fourier_random` fallback behavior.
- Checkpoint migration hooks are contract-tested for `v1` and legacy dispatch plus invalid-migrator rejection.
- Checkpoint migrator registration rejects duplicate keys and invalid registration inputs by default.

Evidence:
- `tests/integration/sampler/test_run_mala_gaussian.py`
- `tests/integration/sampler/test_run_mfm_gaussian.py`
- `tests/integration/sampler/test_mfm_checkpoint_resume.py`
- `tests/integration/data_contracts/test_persistence_contracts.py`
- `tests/e2e/data_contracts/test_end_to_end_output_sanity.py`
- `tests/e2e/data_contracts/test_cli_artifact_outputs.py`

## Planned but Not Implemented (Explicit TODO)

- Checkpoint payload migration implementations beyond current identity normalizers (`legacy_raw_payload`, `v1`).
- Chunked/streaming sample artifact export for very long runs.
