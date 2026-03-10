# Testing Strategy

## Test Pyramid

- Unit tests:
  - acceptance logic in log space
  - kernel transitions satisfy invariants on simple targets
  - transform Jacobian corrections
  - stick-breaking simplex transform roundtrip + Jacobian checks
  - ESS tempering monotonicity and stability
- Contract tests (data contracts):
  - required fields
  - missingness thresholds (NaN/inf rate)
  - value ranges and domain constraints
  - allowed categories/enums (where applicable)
  - shape/uniqueness/integrity
  - artifact schema compatibility (additive field/key tolerance + schema-version gate)
- Integration tests:
  - end-to-end MFM run on toy targets (Gaussian, mixture)
  - toy simplex target run through unconstrained sampling path (MALA + stick-breaking transform)
  - checkpoint/resume equivalence
  - checkpoint envelope compatibility (versioned envelope + unsupported-version rejection)
  - checkpoint migration-hook contracts (legacy + `v1` dispatch and invalid-migrator rejection)
  - determinism with fixed PRNG seeds
  - paper-derived diagnostics parity ordering (`mmd_rbf`/`ksd_imq_u_stat`) against shifted baselines
  - diagnostics threshold-policy gates for release readiness (`ESS`, `KSD`, `MMD`)
- Smoke/perf tests:
  - short, time-bounded run to catch regressions
- E2E CLI artifact contract tests:
  - `flowmh run --config ...` writes schema-validated `config.json`, `metrics.jsonl`, and `samples.npz`

## Required Coverage

- Happy path + failure path + boundary conditions for:
  - local-only mode
  - global-only mode (where applicable)
  - tempering enabled/disabled
  - constrained parameter targets

## Test Layout (Target State)

Tests are organized under `tests/` by intent:

- `tests/unit/`: pure logic and invariants, fast feedback
- `tests/integration/`: multi-module orchestrations and filesystem boundaries
- `tests/e2e/`: minimal user-level flows (CLI/artifacts), very small count
- `tests/helpers/`: shared assertion helpers and small factories (no ad-hoc framework)

## Markers (Snake Case)

Markers are required for suite selection:

- `unit`
- `integration`
- `e2e`
- `slow` (compile/training heavy; used to keep default feedback fast)

## How To Run

```bash
# full suite
pytest

# fast feedback
pytest -m "unit and not slow"

# integration only
pytest -m integration

# e2e only
pytest -m e2e

# exclude slow tests (when slow is applied)
pytest -m "not slow"

# artifact compatibility contract checks
pytest -m unit -q tests/unit/artifacts/test_schemas.py
pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable

# checkpoint compatibility contract checks
pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py
pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__unsupported_schema_version__raises
pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises
```

## Release-Gating Threshold Policy (ESS/KSD/MMD)

Current release-quality thresholds are defined on deterministic toy calibration paths:

| Metric | Threshold Type | Value | Evidence/Test Path |
| --- | --- | --- | --- |
| `ESS ratio` | in-range | `0.60 <= ESS/N <= 0.75` (target config: `ess_frac=0.70`) | `tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band` |
| `MMD (run)` | upper bound | `<= 0.25` | `tests/integration/diagnostics/test_paper_parity_metrics.py` |
| `KSD (run)` | upper bound | `<= 0.50` | `tests/integration/diagnostics/test_paper_parity_metrics.py` |
| `MMD gap (shifted - run)` | lower bound | `>= 0.25` | `tests/integration/diagnostics/test_paper_parity_metrics.py` |
| `KSD gap (shifted - run)` | lower bound | `>= 5.00` | `tests/integration/diagnostics/test_paper_parity_metrics.py` |
| `final beta` | lower bound | `>= 0.99` | `tests/integration/diagnostics/test_paper_parity_metrics.py` |

Threshold verification commands:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

## Threshold Recalibration Governance

Threshold bounds are intentionally treated as living release policy, not static constants.

- Recalibration cadence:
  - every RC/stable release attempt.
  - at least quarterly while current thresholds remain active.
- Mandatory triggers:
  - updates to `jax`/`jaxlib`/`numpy`/`scipy` versions used in CI/runtime.
  - semantic changes to ESS tempering behavior or defaults.
  - semantic changes to diagnostics implementation or deterministic calibration fixtures.
  - sampler changes that materially affect acceptance behavior or sample quality distributions.
- Required evidence path:
  - rerun threshold verification commands above.
  - if values change, update this page plus `docs/implementation/checklists/06_release_readiness.md` in the same packet.
  - record run evidence in `docs/implementation/03_worklog.md`.
