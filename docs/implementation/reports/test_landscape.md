# Test Landscape Report (Deliverable 1)

Scope: current production library under `flowmh/` and current test suite under `tests/`.

Last verified (baseline inventory): 2026-02-06 (local). Addenda updated through 2026-02-09.

## 2026-02-08 Addendum (Threshold Policy Packet)

- Added release-facing diagnostics threshold gates for `ESS`, `KSD`, and `MMD`.
  - Evidence:
    - `tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band`
    - `tests/integration/diagnostics/test_paper_parity_metrics.py::test_mfm_outputs__seed0__meets_threshold_policy`
    - `tests/integration/diagnostics/test_paper_parity_metrics.py::test_mfm_outputs__seed_set__stays_within_calibrated_threshold_envelope`
- Added command-source mappings for threshold gates in:
  - `docs/manifest/10_testing.md`
  - `docs/manifest/09_runbook.md`
  - `docs/implementation/checklists/06_release_readiness.md`
- Risk area update:
  - metrics-policy gap (ESS/KSD/MMD numeric thresholds) moved from open strategy risk to enforced test contract.

## 2026-02-09 Addendum (Checkpoint Migration Contract Packet)

- Added migration-hook contract coverage for checkpoint resume boundaries:
  - `tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload`
  - `tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload`
  - `tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises`
- Release evidence mapping now captures migration-contract execution:
  - `.github/workflows/release.yml` writes `checkpoint_migration_contracts.txt` under `checkpoint_compatibility`.
- Risk area update:
  - migration hook semantics moved from docs-only to executable integration contracts with release-evidence capture.

## Test frameworks and conventions

- Runner/framework: `pytest`
- Config:
  - `pyproject.toml` has `[tool.pytest.ini_options]` with:
    - `addopts = "-q"`
    - `testpaths = ["tests"]`
- Plugins/utilities:
  - `pytest-xdist` is in `.[dev]` deps but is not configured/used in CI currently.
  - No `pytest-cov` in deps/config; no coverage reporting wired.
  - No Hypothesis/property-based testing in suite.
- CI execution:
  - GitHub Actions workflow: `.github/workflows/ci.yml`
  - Python: 3.11
  - Commands:
    - `ruff check .`
    - `ruff format --check .`
    - `pyright`
    - `pytest`
- Conventions (current reality):
  - Flat structure: tests live directly under `tests/` (no `unit/`, `integration/`, `e2e/` split yet).
  - Naming:
    - Files: `tests/test_<topic>.py`
    - Functions: already follow `test_<unit>__<condition>__<expected>()` style in most cases.
  - Markers/tags:
    - None defined. No `@pytest.mark.*` usage observed.

## Current test categories

Current categories inferred from behavior (not from folders/markers):

- Unit-ish tests:
  - ESS tempering utilities (`flowmh/tempering/ess.py`)
  - Softplus transform + change-of-variables wrapper (`flowmh/transforms/softplus.py`, `flowmh/targets/transformed.py`)
- Integration/smoke-ish tests:
  - MALA end-to-end on a Gaussian target via `run_mala` (compiles/executes JAX scan)
  - MFM end-to-end on a Gaussian target via `run_mfm` (includes flow training, tempering, and global steps depending on config)
  - Checkpoint/resume equivalence for MFM
- Not present:
  - Explicit e2e tests (CLI, artifact outputs)
  - Contract/schema tests (configs/artifacts) in pytest suite (only documented as desired)
  - Boundary integration tests (DB/filesystem/network) beyond checkpointing to a tmp dir
  - Performance/bench tests

## Inventory of test files

Note: As of 2026-02-06, the initial flat tests were moved into `tests/unit/` and `tests/integration/` and marked for suite selection. The inventory below reflects the post-move paths.

Collected tests (local): 10 tests across 5 files.

### Sampling: MALA local kernel orchestration

- `tests/integration/sampler/test_run_mala_gaussian.py`
  - Touches:
    - `flowmh/config.py` (`RunConfig`, `MALAConfig`)
    - `flowmh/sampler/mala_sampler.py` (`run_mala`)
    - Transitively: `flowmh/kernels/mala.py` (`mala_step`)
  - Type: integration/smoke
  - Health: ✅ (deterministic seed test exists; basic statistical sanity)

### Sampling: MFM loop (flow training + local/global moves + tempering)

- `tests/integration/sampler/test_run_mfm_gaussian.py`
  - Touches:
    - `flowmh/config.py` (`MFMConfig`, `ESSTemperingConfig`)
    - `flowmh/sampler/mfm_sampler.py` (`run_mfm`)
    - Transitively: `flowmh/flow/*`, `flowmh/kernels/*`, `flowmh/targets/*`, `flowmh/tempering/ess.py`
  - Type: integration/smoke
  - Health: ✅ (shape/finite checks + determinism; light moments sanity)

- `tests/integration/sampler/test_mfm_checkpoint_resume.py`
  - Touches:
    - `flowmh/sampler/mfm_sampler.py` (`run_mfm`, checkpointing path logic)
    - `flowmh/checkpointing/pickle_ckpt.py`
  - Type: integration (filesystem boundary via `tmp_path`)
  - Health: ✅ (resumed run matches continuation tail)

### Tempering utilities (ESS)

- `tests/unit/tempering/test_ess.py`
  - Touches:
    - `flowmh/tempering/ess.py` (`effective_sample_size_from_logw`, `next_beta_from_ess`)
    - `flowmh/config.py` (`ESSTemperingConfig`)
  - Type: unit
  - Health: ✅ (covers trivial ESS + two key properties for beta update)

### Transforms and constrained targets

- `tests/unit/transforms/test_softplus_transform.py`
- `tests/unit/transforms/test_transformed_target.py`
  - Touches:
    - `flowmh/transforms/softplus.py`
    - `flowmh/targets/transformed.py`
  - Type: unit
  - Health: ✅ (roundtrip + manual change-of-variables check)

## Core flows

This section documents the library’s core processes as implied by production code touched by tests.

### Flow A: MALA sampling (local kernel)

- Entry points:
  - `flowmh/sampler/mala_sampler.py:run_mala(key, init_positions, log_prob_fn, cfg)`
  - Underlying kernel step: `flowmh/kernels/mala.py:mala_step(key, state, log_prob_fn, step_size)`
- Invariants (must always hold):
  - Shapes:
    - `init_positions` is rank-2 `[n_chains, dim]`
    - output `samples` is `[n_steps, n_chains, dim]`
  - MH acceptance decision is in log space (no exp overflow in ratio).
  - Deterministic given identical `key` + identical inputs (pure functional).
- Failure modes and edge cases:
  - invalid config: `step_size <= 0` (raises), `n_steps < 1`, `n_chains < 1` (via `RunConfig`)
  - shape mismatch: `init_positions` rank != 2, or first dim != `cfg.n_chains` (raises)
  - target issues: `log_prob_fn` returns NaN/inf; gradients non-finite
  - PyTree positions: `mala_step` supports flattened PyTrees, but this is not covered by tests.
- External dependencies:
  - JAX/XLA compilation/runtime
  - No network/FS; pure compute

### Flow B: MFM sampling loop (Algorithm 1 vertical slice)

- Entry points:
  - `flowmh/sampler/mfm_sampler.py:run_mfm(key, target_log_prob, cfg, init_positions=None, resume_from=None)`
  - Initialization/resume: `flowmh/sampler/mfm_sampler.py:init_mfm(...)`
  - Step transition: `flowmh/sampler/mfm_sampler.py:mfm_one_step(...)`
- Sub-stages:
  1. Initialize base and annealed targets:
     - `flowmh/targets/toy.py:StdNormalTarget`
     - `flowmh/targets/annealed.py:AnnealedTarget` (geometric tempering)
  2. Initialize/train CNF vector-field model:
     - `flowmh/flow/vector_field_net.py:VectorFieldNet`
     - `flowmh/flow/training.py:create_flow_state`, `train_flow_one_step`
  3. Tempering schedule update (optional):
     - `flowmh/tempering/ess.py:next_beta_from_ess`
  4. Local step (MALA) OR global step (flow-informed MH) by schedule:
     - Local: `flowmh/kernels/mala.py:mala_step`
     - Global: `flowmh/kernels/global_flow.py:global_flow_step`
       - CNF transform: `flowmh/flow/cnf.py:cnf_forward_and_logdet`, `cnf_inverse_and_logdet`
  5. Optional checkpointing:
     - `flowmh/checkpointing/pickle_ckpt.py:{save,load}_pickle_checkpoint`
- Invariants (must always hold):
  - `cfg` validation: positive sizes and step sizes, checkpoint interval non-negative.
  - `beta` is in `[0, 1]`; when tempering is enabled it should be non-decreasing and should reach 1.0 if possible.
  - Output shapes:
    - `samples`: `[n_steps, n_chains, dim]`
    - `betas`, `flow_losses`, `local_accept_rate`, `global_accept_rate`: `[n_steps]`
  - No NaNs/infs in core artifacts for typical toy targets (expected for health).
  - Checkpoint/resume should produce exactly equivalent continuation (for deterministic configs).
- Failure modes and edge cases:
  - invalid `init_positions` shape (raises)
  - non-finite values in CNF integration (ODE solver issues / divergence estimator issues)
  - global kernel kind switch (`rwmh` vs `imh`) has separate acceptance math; only `rwmh` path is exercised indirectly today.
  - checkpoint compatibility across versions is unspecified (pickle); tests only cover same-version resume.
- External dependencies:
  - Filesystem (checkpoint dir) for checkpoint tests
  - JAX/XLA compilation/runtime
  - ODE integrator (`jax.experimental.ode.odeint`)

### Flow C: Constrained parameterization via transforms

- Entry points:
  - `flowmh/transforms/softplus.py:SoftplusTransform`
  - `flowmh/targets/transformed.py:TransformedTarget.log_prob_u(u)`
- Invariants:
  - Forward/inverse are stable enough to roundtrip for representative inputs.
  - `log_prob_u` includes the Jacobian correction term consistently.
- Failure modes and edge cases:
  - numerical issues for extreme values (`expm1`, `log` stability); only modest values tested.
  - transform protocol contracts (`flowmh/transforms/protocols.py`) not directly tested.
- External dependencies:
  - None beyond JAX

## Current test suite issues

Concrete issues observed today:

- [x] Flat test layout (no explicit unit/integration/e2e separation); hard to run “just unit fast tests”. (Addressed 2026-02-06: tests moved into `tests/unit/` and `tests/integration/`.)
- [x] No markers/tags (`unit`, `integration`, `slow`, etc.); CI and local workflows can’t select subsets reliably. (Addressed 2026-02-06: markers registered; tests marked.)
- [x] Integration tests are compile-heavy; local `pytest -q` took ~80s wall time on 2026-02-06 even for 10 tests (dominated by JAX compilation).
- [x] “Statistical sanity” assertions are present (moments) but are not standardized (tolerances are ad-hoc, not contextualized by chain length/burn-in).
- [x] No systematic coverage for failure paths (invalid config values, shape errors, NaN propagation policies).
- [ ] Flakiness from uncontrolled time/randomness.
  - Note: current tests do use explicit JAX PRNG keys, so randomness is controlled; time is not used.
- [x] No tests for key boundaries:
  - global kernel variant `imh`
  - CNF forward/inverse consistency and logdet sign correctness as an explicit contract
  - MALA PyTree support (flatten/unravel path)
  - checkpoint resume when tempering is enabled and/or when global steps occur

## Risk areas / missing coverage

High-signal gaps (must-cover for library reliability):

- [x] Global flow-informed MH acceptance is only indirectly exercised; no focused unit tests for acceptance math in `flowmh/kernels/global_flow.py`.
- [x] CNF transform contracts are untested:
  - forward/inverse approximate identity on a trivial vector field (or small config)
  - logdet sign conventions and divergence estimator mode (`exact` vs `hutchinson`)
- [x] Kernel-level invariants missing:
  - MALA step acceptance monotonicity is not required, but basic invariants are (finite log_alpha, consistent proposed shape, PyTree handling).
- [x] Tempering edge cases:
  - `next_beta_from_ess` behavior when `beta_prev` is close to 1
  - numerical stability with extreme `log_ratio` values
- [x] Config validation gaps:
  - `_validate_cfg` has multiple branches; tests don’t cover invalid inputs.
- [x] Diagnostics modules are untested (`flowmh/diagnostics/*`).
- [x] “Data contracts” / range & completeness checks are not present at all in this codebase yet (required by the refactor mission).
  - This library’s primary artifacts are arrays (`samples`, `betas`, `flow_losses`, accept rates); contract checks should apply to these artifacts per stage.

## Refactor opportunities

Where to improve structure and maintainability (while keeping behavioral focus):

- [x] Introduce explicit test pyramid folders and markers:
  - `tests/unit/` for pure logic (tempering, transforms, kernels acceptance math)
  - `tests/integration/` for JAX-compiled orchestrations (run_mala/run_mfm, checkpointing)
  - `tests/e2e/` reserved for future CLI/artifacts
- [x] Standardize deterministic “toy target” fixtures:
  - common Gaussian target factory (log_prob, dim, init positions)
  - consistent burn-in and moment-check helpers (or deterministic fixed fixture checks)
- [x] Add focused contract assertions (debug-first error messages):
  - required fields present in result objects
  - missingness thresholds (NaN rates) for arrays at each stage
  - value ranges for betas in [0,1], accept rates in [0,1], finite losses, sample shapes
  - uniqueness/integrity (e.g., step index monotonicity in checkpoints; no duplicate step artifacts)
- [x] Add unit tests for the riskiest numerical contracts:
  - CNF forward/inverse roundtrip on a controlled/simple vector field net config
  - global kernel `imh` path correctness on a Gaussian target
  - MALA PyTree support on a simple PyTree position (e.g., dict/tuple)

## 2026-02-09 Addendum (Prompt-09 O2 Compatibility Contracts)

- Added explicit artifact-compatibility contract coverage:
  - `tests/unit/artifacts/test_schemas.py` for schema-version gate and additive-field tolerance.
  - `tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable` for end-to-end additive-field/key tolerance.
- Artifact contract gap status:
  - O2 compatibility-contract gap is now closed for current `v1` artifact surfaces.
