# API Contracts

This page defines implementation-backed API/boundary contracts used by the current architecture.

## Public API Surface

### Stable exports (top-level)

- `run_mala`, `run_mfm`
- `MALAConfig`, `RunConfig`, `MFMConfig`
- `MALAResult`, `MFMResult`
- `Target`

Evidence: `flowmh/__init__.py`.

### CLI boundary surface

- `flowmh run --config <json>` validates `CLIRunConfig`, executes `run_mfm`, and writes artifact files:
  - `config.json` (`RunArtifactConfig`)
  - `metrics.jsonl` (`MetricRecord` per line)
  - `samples.npz` (required tensor keys)
- Failure contract:
  - returns exit code `2` for usage/config validation errors,
  - returns exit code `1` for run-time execution failures.
- Evidence: `flowmh/cli.py`, `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py`.

### Call contracts

- `run_mala(key, init_positions, log_prob_fn, cfg) -> MALAResult`
  - Input shape contract: `init_positions` is `[n_chains, dim]` and `n_chains == cfg.n_chains`.
  - Failure contract: raises `ValueError` for shape mismatch.
  - Evidence: `flowmh/sampler/mala_sampler.py`.

- `run_mfm(key=..., target_log_prob=..., cfg=..., init_positions=None, resume_from=None) -> MFMResult`
  - Config contract: validates key numeric constraints (`n_steps`, `n_chains`, `dim`, `kq`, step sizes, checkpoint settings).
  - Resume contract: checkpoint payload can restore run continuation.
  - Evidence: `flowmh/sampler/mfm_sampler.py`.

## Target and Transform Boundaries

### Target contract

- `Target.log_prob(x: jax.Array) -> jax.Array`.
- MVP canonical state shape is vector-valued `jax.Array`; PyTree support is presently stronger in kernels than in protocol docs.
- Evidence: `flowmh/targets/protocols.py`, `flowmh/kernels/mala.py`.

### Annealed target contract

- `AnnealedTarget.log_prob_beta(x, beta)` defines geometric tempering bridge.
- `AnnealedTarget.log_ratio(x)` provides `log(pi/pi0)` for ESS schedule updates.
- Evidence: `flowmh/targets/annealed.py`.

### Transformed target contract

- `TransformedTarget.log_prob_u(u) = log_prob_x(f(u)) + log|det J_f(u)|`.
- Evidence: `flowmh/targets/transformed.py`, `flowmh/transforms/protocols.py`.

### Simplex transform contract

- `StickBreakingTransform(n_categories=K)` maps unconstrained `u` with shape `[K-1]` to simplex `x` with shape `[K]`.
- Inverse requires strictly positive simplex coordinates summing to `1` (within tolerance).
- `forward_log_det_jacobian(u)` matches the Jacobian determinant of the first `K-1` simplex coordinates with respect to `u`.
- Evidence: `flowmh/transforms/stick_breaking.py`, `tests/unit/transforms/test_stick_breaking_transform.py`.

## Kernel and Flow Component Interfaces

### Local kernel contract

- `mala_step(key, state, log_prob_fn, step_size) -> (MALAState, MALAInfo)`.
- Acceptance is computed in log space; `step_size` must be positive.
- Evidence: `flowmh/kernels/mala.py`.

### Global flow kernel contract

- `global_flow_step(..., cfg.kind in {"rwmh", "imh"}) -> (MALAState, accepted)`.
- Uses CNF inverse/forward transforms plus MH correction in log space.
- Evidence: `flowmh/kernels/global_flow.py`, `flowmh/flow/cnf.py`.

### Tempering contract

- `next_beta_from_ess(beta_prev, log_ratio, cfg)` returns monotone `beta` in `[beta_prev, 1]`.
- Evidence: `flowmh/tempering/ess.py`.

## Result Contracts

### `MALAResult`

- `samples`: `[n_steps, n_chains, dim]`
- `acceptance_rate`: scalar mean acceptance across chains/steps
- Evidence: `flowmh/sampler/mala_sampler.py`.

### `MFMResult`

- `samples`: `[n_steps, n_chains, dim]`
- `betas`: `[n_steps]`
- `flow_losses`: `[n_steps]`
- `local_accept_rate`: `[n_steps]` (may include `NaN` on global-only steps)
- `global_accept_rate`: `[n_steps]` (may include `NaN` on local-only steps)
- Evidence: `flowmh/sampler/mfm_sampler.py`, `tests/e2e/data_contracts/test_end_to_end_output_sanity.py`.

## Artifact Output Contracts (CLI)

- `RunArtifactConfig` is serialized to `config.json` and re-validated after write.
- `MetricRecord` lines in `metrics.jsonl` enforce:
  - 1-based `step`
  - `beta` in `[0, 1]`
  - finite `flow_loss`
  - acceptance values either `null` or finite in `[0, 1]`
- `samples.npz` must include:
  - `samples`, `betas`, `flow_losses`, `local_accept_rate`, `global_accept_rate`
  - shapes consistent with run dimensions/steps
- Evidence: `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`.

## Persistence Contract (Checkpoint Boundary)

### Storage

- Path convention: `<checkpoint_dir>/mfm_step_<step>.pkl`
- Versioned envelope fields:
  - `kind` (`flowmh.mfm_checkpoint`)
  - `schema_version` (`v1`)
  - `payload` (fields mirror `MFMCheckpoint` dataclass content)
- Unsupported checkpoint `schema_version` values fail fast on resume.
- Evidence: `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py`.

### Safety and trust

- Checkpoints are pickle-based; loading untrusted payloads is not safe.
- Evidence: `README.md`, `flowmh/checkpointing/pickle_ckpt.py`.

## Verification Traceability

Canonical verification command sources:
- CI command list: `.github/workflows/ci.yml`
- Local command guidance: `docs/manifest/09_runbook.md`
- Test markers and suite shape: `pyproject.toml`

Recent evidence used by this architecture pass:
- `pyright` -> passed
- `pytest -q` -> passed
- `ruff check flowmh tests scripts` -> passed
- `ruff format --check flowmh tests scripts` -> passed
- `pytest -m integration -q tests/integration/transforms/test_simplex_target_mala.py` -> passed
- `pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py` -> passed
