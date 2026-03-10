# Data Formats Reference

## In-memory outputs

### `MALAResult`

| Field | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `samples` | `jax.Array` | `[n_steps, n_chains, dim]` | chain states by step |
| `acceptance_rate` | `jax.Array` | scalar | mean acceptance |

Source: `flowmh/sampler/mala_sampler.py`.

### `MFMResult`

| Field | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `samples` | `jax.Array` | `[n_steps, n_chains, dim]` | chain states by step |
| `betas` | `jax.Array` | `[n_steps]` | tempering schedule values |
| `flow_losses` | `jax.Array` | `[n_steps]` | flow matching losses |
| `local_accept_rate` | `jax.Array` | `[n_steps]` | local acceptance per step (NaN on global-only step) |
| `global_accept_rate` | `jax.Array` | `[n_steps]` | global acceptance per step (NaN on local-only step) |

Source: `flowmh/sampler/mfm_sampler.py`.

## CLI artifact outputs

The `flowmh run --config ...` command writes:

- `config.json`
- `metrics.jsonl`
- `samples.npz`

### `config.json` schema (`RunArtifactConfig`)

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | `"v1"` | config artifact schema version |
| `seed` | `int` | PRNG seed used for run |
| `output_dir` | `str` | artifact output directory |
| `target` | `TargetConfig` | target spec used by CLI |
| `mfm` | `MFMCLIConfig` | sampler options used by CLI |
| `resolved_target_dim` | `int` | effective run dimension |
| `checkpoint_dir` | `str \| null` | checkpoint folder when enabled |

Source: `flowmh/artifacts/schemas.py`.

### `metrics.jsonl` schema (`MetricRecord`, one line per step)

| Field | Type | Meaning |
| --- | --- | --- |
| `step` | `int` | 1-based sampler step index |
| `beta` | `float` | tempering beta (`[0,1]`) |
| `flow_loss` | `float` | flow matching loss |
| `local_accept_rate` | `float \| null` | local acceptance (`null` when not applicable) |
| `global_accept_rate` | `float \| null` | global acceptance (`null` when not applicable) |

Source: `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py`.

### `samples.npz` keys and shapes

| Key | Shape |
| --- | --- |
| `samples` | `[n_steps, n_chains, dim]` |
| `betas` | `[n_steps]` |
| `flow_losses` | `[n_steps]` |
| `local_accept_rate` | `[n_steps]` |
| `global_accept_rate` | `[n_steps]` |

Source: `flowmh/artifacts/io.py`.

## Artifact Compatibility Contract (`v1`)

- `config.json` and `metrics.jsonl` consumers are additive-field tolerant:
  - unknown fields are ignored while required fields remain enforced.
- `samples.npz` validation is additive-key tolerant:
  - extra keys are allowed as long as required keys and required shapes are valid.
- `schema_version` in `config.json` is the compatibility gate:
  - unknown schema versions are rejected.
  - breaking schema changes must bump `schema_version`.

Compatibility verification paths:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/artifacts/test_schemas.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable
```

## Checkpoint file format

- Filename pattern: `mfm_step_<step>.pkl`
- Serialization: Python pickle
- Envelope schema (`v1`):
  - `kind`: `flowmh.mfm_checkpoint`
  - `schema_version`: `v1`
  - `payload`: checkpoint state mapping
- Payload keys:
  - `step`, `key`, `beta`, `chain_position`, `chain_log_prob`, `chain_grad_log_prob`, `flow_params`, `flow_opt_state`, `flow_fourier_random`
- Compatibility behavior:
  - legacy pre-envelope payload dicts are loadable and normalized through the legacy migration hook.
  - envelope `schema_version: v1` payloads are loadable through the `v1` migration hook.
  - legacy and `v1` payloads missing `flow_fourier_random` are normalized with a backfilled `None` value.
  - when `flow_fourier_random` is `None`, resume deterministically derives fallback Fourier randomness from checkpoint key state.
  - repeated resumes from the same migrated payload are deterministic for the fallback Fourier-random path under fixed runtime/toolchain.
  - checkpoint `step` must be an integer scalar >= 1; invalid types/shapes fail fast with explicit errors.
  - resuming from a checkpoint at the configured terminal step (`checkpoint.step == n_steps`) returns an explicit empty `MFMResult` (no additional steps to execute).
  - resuming from a checkpoint beyond configured horizon (`checkpoint.step > n_steps`) fails fast with a bounded `ValueError` explaining the mismatch.
  - missing required payload fields other than `flow_fourier_random` remain hard failures.
  - unsupported envelope `schema_version` values are rejected unless a migrator is registered via `register_mfm_checkpoint_payload_migrator(...)`.
- Migration/normalization hook:
  - `normalize_mfm_checkpoint_payload(...)` dispatches schema-specific payload migration.
  - `register_mfm_checkpoint_payload_migrator(schema_version, migrator, overwrite=False)` is the supported extension path.
  - registration rejects duplicate schema-version keys by default; pass `overwrite=True` only for explicit replacement.
  - registration validates schema-version key shape (string, non-empty, no leading/trailing whitespace) and callable migrator values.
  - `supported_mfm_checkpoint_schema_versions(...)` reports currently registered versions.
  - `MFM_CHECKPOINT_PAYLOAD_MIGRATORS` remains the backing registry map.
  - current built-in migrators: `legacy_raw_payload` and `v1` (default normalization with `flow_fourier_random` backfill when absent).

Sources:
- `flowmh/sampler/mfm_sampler.py`
- `flowmh/checkpointing/pickle_ckpt.py`

## Validation coverage

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_end_to_end_output_sanity.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises tests/integration/data_contracts/test_persistence_contracts.py::test_register_migrator__new_schema_version__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_register_migrator__duplicate_without_overwrite__raises tests/integration/data_contracts/test_persistence_contracts.py::test_register_migrator__invalid_schema_version__raises tests/integration/data_contracts/test_persistence_contracts.py::test_register_migrator__non_string_schema_version__raises tests/integration/data_contracts/test_persistence_contracts.py::test_register_migrator__non_callable__raises
```

## Versioning notes

- In-memory API structures follow package versioning policy.
- `config.json` uses explicit `schema_version` (`v1`).
- Checkpoint payload schema is now explicitly version-tagged (`schema_version: v1` in envelope).
