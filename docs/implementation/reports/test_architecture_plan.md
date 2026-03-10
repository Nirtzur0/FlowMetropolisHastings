# Target Test Architecture Plan (Deliverable 2)

Scope: `flowmh/` production library and pytest suite in `tests/`.

Goal: make tests easy to find by flow, fast to iterate (unit majority), and explicit about boundary contracts (including required `data_contracts/` modules).

## Proposed folder tree

```text
tests/
  conftest.py
  helpers/
    assertions.py
    factories.py
  unit/
    data_contracts/
      test_required_fields.py
      test_missingness_thresholds.py
      test_value_ranges.py
      test_allowed_categories.py
      test_shape_and_uniqueness.py
    kernels/
      test_mala_step.py
      test_global_flow_step.py
    tempering/
      test_ess.py
    transforms/
      test_softplus_transform.py
      test_transformed_target.py
    flow/
      test_cnf_contracts.py
      test_vector_field_net.py
  integration/
    data_contracts/
      test_boundary_payload_contracts.py
      test_persistence_contracts.py
    sampler/
      test_run_mala_gaussian.py
      test_run_mfm_gaussian.py
      test_mfm_checkpoint_resume.py
  e2e/
    data_contracts/
      test_end_to_end_output_sanity.py
```

Notes:
- We keep `tests/helpers/*` small and “assertion-first” (no ad-hoc framework).
- We keep unit tests focused on deterministic contracts and invariants; anything that trains the flow or runs long JAX loops goes to integration.
- E2E stays minimal; it is reserved for “user-level” entry points (CLI/artifact outputs). Until CLI exists, E2E will be a single sanity run and contract checks on final artifacts.

## Module responsibilities

### `tests/unit/`

What belongs here:
- Pure logic and invariants for small units (functions/classes) where the test intent is stable.
- Kernel-level acceptance logic contracts (log-space acceptance, bounds, finite outputs).
- Deterministic math contracts (ESS behavior, transform Jacobians).
- Small CNF contract tests that avoid long ODE integrations (tiny dims, minimal `CNFConfig`).

Must never go here:
- Anything that needs filesystem, long training loops, or multi-step sampling runs that are dominated by compilation/runtime.

Markers/tags:
- `@pytest.mark.unit` (default for these tests)
- Optional: `@pytest.mark.slow` for any unit test that still compiles ODEs and is expensive.

### `tests/integration/`

What belongs here:
- Full orchestrations that stitch multiple subsystems:
  - `run_mala(...)`
  - `run_mfm(...)` including flow training, tempering updates, and global moves
- Checkpointing via tmp filesystem
- Boundary contract checks (checkpoint payload format, resume equivalence)

Must never go here:
- CLI-only end-to-end flows (those go to `tests/e2e/`).

Markers/tags:
- `@pytest.mark.integration`
- `@pytest.mark.slow` on the compile-heavy tests by default (recommended), with CI deciding whether to include/exclude.

### `tests/e2e/`

What belongs here:
- Minimal count of critical “user flows”:
  - CLI invocation (when CLI exists)
  - Producing artifacts (schema validated) (when artifacts exist)
  - End-to-end output sanity contracts

Must never go here:
- Detailed algorithm math tests (unit) or module stitching tests (integration).

Markers/tags:
- `@pytest.mark.e2e`
- Usually also `@pytest.mark.slow`

### `tests/helpers/`

What belongs here:
- Debug-first assertion helpers that standardize:
  - range checks
  - missingness checks
  - required-fields checks for result objects
  - uniqueness/integrity checks
- Small factories/builders for common domain objects:
  - Gaussian log-prob functions
  - deterministic init positions
  - minimal configs (`RunConfig`, `MFMConfig`, `CNFConfig`) for tests

Must never go here:
- Custom test frameworks, plugin-like indirection, or large fixture DSLs.

## Old -> New mapping table

This is the move plan for the current test suite (plus new required `data_contracts/` modules).

| Old path | New path | Reason |
| --- | --- | --- |
| `tests/test_tempering_ess.py` | `tests/unit/tempering/test_ess.py` | Unit: pure ESS logic |
| `tests/test_transforms_softplus.py` | `tests/unit/transforms/test_softplus_transform.py` and `tests/unit/transforms/test_transformed_target.py` | Split by responsibility (transform vs change-of-variables wrapper) |
| `tests/test_mala_gaussian.py` | `tests/integration/sampler/test_run_mala_gaussian.py` | Integration: end-to-end sampling loop |
| `tests/test_mfm_gaussian.py` | `tests/integration/sampler/test_run_mfm_gaussian.py` | Integration: full MFM loop + flow training |
| `tests/test_mfm_checkpoint_resume.py` | `tests/integration/sampler/test_mfm_checkpoint_resume.py` | Integration + filesystem boundary |
| (new) | `tests/unit/data_contracts/test_required_fields.py` | Required “data contracts” suite |
| (new) | `tests/unit/data_contracts/test_missingness_thresholds.py` | Required “data contracts” suite |
| (new) | `tests/unit/data_contracts/test_value_ranges.py` | Required “data contracts” suite |
| (new) | `tests/unit/data_contracts/test_allowed_categories.py` | Required, adapted: enums/config kinds |
| (new) | `tests/unit/data_contracts/test_shape_and_uniqueness.py` | Required “data contracts” suite |
| (new) | `tests/integration/data_contracts/test_boundary_payload_contracts.py` | Required: checkpoint payload boundary |
| (new) | `tests/integration/data_contracts/test_persistence_contracts.py` | Required: checkpoint resume/read/write contracts |
| (new) | `tests/e2e/data_contracts/test_end_to_end_output_sanity.py` | Required: end-to-end artifact sanity |
| (new) | `tests/unit/kernels/test_mala_step.py` | Add missing unit coverage for kernel invariants, PyTree support |
| (new) | `tests/unit/kernels/test_global_flow_step.py` | Add missing unit coverage for `imh` path + acceptance invariants |
| (new) | `tests/unit/flow/test_cnf_contracts.py` | Add missing unit coverage for CNF forward/inverse + logdet conventions |
| (new) | `tests/unit/flow/test_vector_field_net.py` | Add minimal shape/contract tests for VF net |

## Fixture strategy

### Global fixtures (`tests/conftest.py`)

Keep minimal and stable:
- `key()` fixture returning a base PRNG key (but prefer explicit keys in each test for clarity).
- Optional: configure pytest markers registration (to avoid “unknown marker” warnings).

Avoid:
- global monkeypatching of JAX settings
- global implicit RNG or shared mutable state

### Per-feature fixtures

Prefer local fixtures inside the test module when:
- they are used by 1–2 tests in that module
- they are feature-specific (e.g., a toy target log-prob)

### Factories/builders (`tests/helpers/factories.py`)

Factories to standardize setup and reduce duplication:
- `make_gaussian_log_prob(dim: int) -> Callable[[jax.Array], jax.Array]`
- `make_mala_cfg(n_steps: int, n_chains: int, step_size: float) -> RunConfig`
- `make_mfm_cfg(..., *, enable_tempering: bool, global_kernel_kind: Literal["rwmh","imh"], checkpoint_dir: str | None) -> MFMConfig`
- `zeros_init_positions(n_chains: int, dim: int) -> jax.Array`

### Assertion helpers (`tests/helpers/assertions.py`)

Must include (required by mission; adapted to this domain of array artifacts):
- `assert_required_fields(obj, fields, context="...")`
- `assert_missing_rate(table_or_array, field_or_none, max_rate, context="...")`
- `assert_in_range(values, min=None, max=None, allow_nan=False, context="...")`
- `assert_allowed_values(values, allowed, context="...")`
- `assert_unique(values, context="...")`
- `assert_probability_vector(vec, tol=1e-6, context="...")` (used for e.g. normalized weights; if not applicable, keep but unused)

Contract tests will use these helpers so failures print:
- which feature failed
- expected constraint
- observed stats (rate/min/max)
- small sample of offending values
- stage/context string (e.g. `"run_mfm:flow_losses"`)

## Dependency strategy

- Unit tests:
  - No filesystem and no real external dependencies.
  - JAX-only compute allowed, but keep dims/steps tiny to reduce compile burden.
- Integration tests:
  - Allowed: filesystem via `tmp_path` (checkpointing).
  - Still no network.
  - Keep sizes conservative; prefer verifying invariants and determinism rather than tight statistical targets.
- E2E tests:
  - Currently: “end-to-end output sanity” for one small run.
  - Future: CLI tests and artifact schema validation when those exist.

Time determinism:
- Avoid wall-clock time.
- Prefer explicit `jax.random.PRNGKey(...)` in every test to avoid fixture-coupled randomness.

## Test pyramid + selection policy

Target ratio:
- Unit: ~70–85%
- Integration: ~15–30%
- E2E: minimal (1–3 tests)

Markers (snake_case):
- `unit`
- `integration`
- `e2e`
- `slow` (compile/training heavy)

Example commands:

```bash
# full suite
pytest

# fast feedback (unit only)
pytest -m unit

# integration only
pytest -m integration

# e2e only
pytest -m e2e

# exclude slow (if we mark compile-heavy tests)
pytest -m "not slow"
```

## Coverage goals

Must-cover flows (happy + failure where meaningful):

- MALA (`run_mala`, `mala_step`)
  - happy path: shapes, determinism, finite values
  - failure: invalid shapes and step size
  - PyTree: flatten/unravel contract

- MFM (`run_mfm`, `init_mfm`, `mfm_one_step`)
  - happy path: shapes, determinism, finite values
  - tempering: beta monotonic and bounded, reaches 1 when possible
  - global kernel: both `rwmh` and `imh` code paths
  - checkpoint/resume: payload contract + equivalence

- CNF contracts (`cnf_forward_and_logdet`, `cnf_inverse_and_logdet`)
  - forward/inverse approximate roundtrip on minimal configs
  - logdet sign conventions (explicit)

- Data contracts (required suites across unit/integration/e2e)
  - required fields exist on result objects
  - missingness thresholds (NaN rates) for `samples`, `betas`, `flow_losses`, accept rates
  - value ranges: betas in [0,1], accept rates in [0,1], finite losses, finite samples
  - shape and uniqueness: consistent shapes, step counts, checkpoint step integrity

## Implementation plan (small commits)

Commit 1: scaffolding + moves only (no semantic changes)
- Create new folders under `tests/`
- Move/rename existing tests
- Add markers and register them in pytest config

Commit 2: rewrite worst offenders for readability and AAA
- Split mixed-responsibility tests (e.g., softplus vs transformed target)
- Standardize naming and assertions

Commit 3: introduce helpers (factories + assertions)
- Add `tests/helpers/assertions.py` and `tests/helpers/factories.py`
- Replace duplication in integration tests with factories

Commit 4: coverage completion for missing core flows
- Add unit tests for kernels, CNF, global kernel `imh`, and config validation
- Add required `data_contracts/` suites across unit/integration/e2e

Commit 5: cleanup
- Remove dead code paths in tests (if any)
- Ensure suite selection via markers works locally and in CI

## Move/Rename Checklist (Acceptance Criteria)

- [ ] Move current tests into `unit/` and `integration/` folders per mapping table.
  - AC: `pytest -q` passes; `pytest -q --collect-only` shows tests under new paths; no duplicate test names.
- [ ] Add markers (`unit`, `integration`, `e2e`, `slow`) and register markers.
  - AC: `pytest -q` passes without “unknown marker” warnings; `pytest -m unit` runs only unit tests.
- [ ] Add required `data_contracts/` modules (unit/integration/e2e) using shared assertion helpers.
  - AC: contract failures show actionable context strings and samples of offending values.

## 2026-02-08 Addendum (Prompt-09 Threshold Packet)

- Added a dedicated diagnostics-threshold cluster under existing architecture:
  - integration calibration + enforcement gates in `tests/integration/diagnostics/test_paper_parity_metrics.py`
  - ESS threshold policy gate in `tests/unit/tempering/test_ess.py`
- Command-source evidence was synchronized so threshold gates are runnable from:
  - `docs/manifest/09_runbook.md`
  - `docs/manifest/10_testing.md`
  - `docs/implementation/checklists/06_release_readiness.md`
- Architecture boundary note:
  - no new top-level folders were required; threshold policy is implemented as contract tests within existing `unit` + `integration` diagnostics boundaries.

## 2026-02-09 Addendum (Prompt-09 O2 Compatibility Contracts)

- Architecture scope change:
  - no new test-layer folders were added; compatibility coverage was integrated into existing artifact contract modules.
- Added contract responsibilities:
  - `tests/unit/artifacts/test_schemas.py`: schema evolution guardrails (`schema_version` rejection + additive-field tolerance).
  - `tests/e2e/data_contracts/test_cli_artifact_outputs.py`: CLI artifact compatibility behavior under additive payload changes.
- Routing impact:
  - O2 compatibility-contract objective is now complete; next packet is rerouted away from repeated implementation loops.

## 2026-02-09 Addendum (Prompt-09 B18 Migration Contracts)

- Architecture scope change:
  - no new folders were required; migration behavior was covered within existing checkpoint persistence contracts.
- Added contract responsibilities:
  - `tests/integration/data_contracts/test_persistence_contracts.py` now validates:
    - `v1` migrator dispatch controls normalized payload semantics,
    - legacy migrator dispatch controls normalized payload semantics,
    - invalid migrator outputs fail fast with a typed contract error.
- Release-evidence alignment:
  - `checkpoint_compatibility` workflow evidence now includes `checkpoint_migration_contracts.txt` so migration contract checks are captured in RC artifacts.
