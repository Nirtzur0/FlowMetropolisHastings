# Checklist: Test Refactor (Deliverable 3)

Rule: a checkbox is only checked when the change is implemented, reviewed, and the `Verify:` commands were run (rerun if needed for stability).

## 0) Preflight

- [x] Create test markers and suite selection model (`unit`, `integration`, `e2e`, `slow`) and register markers.
  - AC: `pytest -q` passes with zero unknown-marker warnings; `pytest -m unit` and `pytest -m integration` select the expected tests.
  - Verify:
    - `pytest`
    - `pytest -q -m unit`
    - `pytest -m integration -v`
  - Files:
    - `pyproject.toml` (pytest marker registration / addopts as needed)
    - `tests/conftest.py` (if required)
  - Docs:
    - `docs/manifest/10_testing.md`
    - `docs/manifest/11_ci.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: keep single unmarked suite (rejected: no deterministic subset selection)

## 1) Scaffolding and moves (no semantic changes)

- [x] Create the new `tests/` folder structure from the plan.
  - AC: directories exist; `pytest -q --collect-only` works.
  - Verify:
    - `pytest -q --collect-only`
  - Files:
    - `tests/unit/`
    - `tests/integration/`
    - `tests/e2e/`
    - `tests/helpers/`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: incremental per-feature folders (N/A)

- [x] Move `tests/test_tempering_ess.py` -> `tests/unit/tempering/test_ess.py`.
  - AC: identical assertions; marked `unit`; no behavior changes.
  - Verify:
    - `pytest -q -m unit tests/unit/tempering/test_ess.py`
  - Files:
    - `tests/unit/tempering/test_ess.py`
    - remove `tests/test_tempering_ess.py`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: keep in root (rejected: flat layout)

- [x] Move `tests/test_mala_gaussian.py` -> `tests/integration/sampler/test_run_mala_gaussian.py`.
  - AC: identical assertions; marked `integration`; deterministic seed test preserved.
  - Verify:
    - `pytest -m integration -v tests/integration/sampler/test_run_mala_gaussian.py`
  - Files:
    - `tests/integration/sampler/test_run_mala_gaussian.py`
    - remove `tests/test_mala_gaussian.py`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: mark as unit (rejected: long run dominated by compilation)

- [x] Move `tests/test_mfm_gaussian.py` -> `tests/integration/sampler/test_run_mfm_gaussian.py`.
  - AC: identical assertions; marked `integration` (and likely `slow`); deterministic seed test preserved.
  - Verify:
    - `pytest -m integration -v tests/integration/sampler/test_run_mfm_gaussian.py`
  - Files:
    - `tests/integration/sampler/test_run_mfm_gaussian.py`
    - remove `tests/test_mfm_gaussian.py`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: split into smaller unit tests only (rejected: need at least one orchestration test)

- [x] Move `tests/test_mfm_checkpoint_resume.py` -> `tests/integration/sampler/test_mfm_checkpoint_resume.py`.
  - AC: identical assertions; marked `integration`; uses `tmp_path` only.
  - Verify:
    - `pytest -m integration -v tests/integration/sampler/test_mfm_checkpoint_resume.py`
  - Files:
    - `tests/integration/sampler/test_mfm_checkpoint_resume.py`
    - remove `tests/test_mfm_checkpoint_resume.py`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: unit-test checkpointing only (insufficient: needs equivalence contract)

- [x] Split and move `tests/test_transforms_softplus.py` into two unit modules.
  - AC: transform roundtrip and transformed target jacobian tests are in separate files; names match conventions.
  - Verify:
    - `pytest -q -m unit tests/unit/transforms/test_softplus_transform.py`
    - `pytest -q -m unit tests/unit/transforms/test_transformed_target.py`
  - Files:
    - `tests/unit/transforms/test_softplus_transform.py`
    - `tests/unit/transforms/test_transformed_target.py`
    - remove `tests/test_transforms_softplus.py`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: keep combined (rejected: mixed responsibility)

## 2) Helpers (factories + assertions)

- [x] Add `tests/helpers/assertions.py` with debug-first contract assertions (required).
  - AC: helpers exist; error messages include context and sample offending values; < ~120 LOC unless ADR recorded.
  - Verify:
    - `pytest -q -m unit`
  - Files:
    - `tests/helpers/assertions.py`
  - Docs:
    - `docs/manifest/12_conventions.md` (helper conventions)
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
    - `docs/manifest/03_decisions.md` (only if helpers exceed ~120 LOC)
  - Alternatives: third-party assertion libs (prefer pytest-native + small helpers)

- [x] Add `tests/helpers/factories.py` for shared domain setup.
  - AC: shared Gaussian target/config builders; tests become shorter without hiding behavior.
  - Verify:
    - `pytest -q -m unit`
    - `pytest -m integration -v`
  - Files:
    - `tests/helpers/factories.py`
  - Docs:
    - `docs/manifest/12_conventions.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: fixtures-only approach (rejected: tends to hide Arrange section)

## 3) Required Data Contracts Suites

- [x] Implement `tests/unit/data_contracts/test_required_fields.py`.
  - AC: asserts required fields on `MALAResult`/`MFMResult` (samples, rates, betas, losses); actionable failure messages.
  - Verify:
    - `pytest -q -m unit tests/unit/data_contracts/test_required_fields.py`
  - Files:
    - `tests/unit/data_contracts/test_required_fields.py`
  - Docs:
    - `docs/manifest/10_testing.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: rely on attribute access errors (rejected: low signal)

- [x] Implement `tests/unit/data_contracts/test_missingness_thresholds.py`.
  - AC: NaN/inf missingness thresholds for outputs (samples, losses, accept rates) with clear stage context.
  - Verify:
    - `pytest -q -m unit tests/unit/data_contracts/test_missingness_thresholds.py`
  - Files:
    - `tests/unit/data_contracts/test_missingness_thresholds.py`
  - Docs:
    - `docs/manifest/10_testing.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: ad-hoc `isfinite().all()` (rejected: no stats/context)

- [x] Implement `tests/unit/data_contracts/test_value_ranges.py`.
  - AC: betas in [0,1]; accept rates in [0,1]; losses finite and within broad sanity bounds (only if stable).
  - Verify:
    - `pytest -q -m unit tests/unit/data_contracts/test_value_ranges.py`
  - Files:
    - `tests/unit/data_contracts/test_value_ranges.py`
  - Docs:
    - `docs/manifest/10_testing.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: only “finite” checks (rejected: range bugs are common)

- [x] Implement `tests/unit/data_contracts/test_allowed_categories.py` (domain-adapted).
  - AC: enums/config categories (e.g., `GlobalFlowKernelKind`) validated where exposed; policy for unknowns is explicit.
  - Verify:
    - `pytest -q -m unit tests/unit/data_contracts/test_allowed_categories.py`
  - Files:
    - `tests/unit/data_contracts/test_allowed_categories.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: N/A

- [x] Implement `tests/unit/data_contracts/test_shape_and_uniqueness.py`.
  - AC: shapes match config; step counts consistent; checkpoint step monotonicity where applicable.
  - Verify:
    - `pytest -q -m unit tests/unit/data_contracts/test_shape_and_uniqueness.py`
  - Files:
    - `tests/unit/data_contracts/test_shape_and_uniqueness.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: duplicate checks spread across tests (rejected: hard to debug)

- [x] Implement `tests/integration/data_contracts/test_boundary_payload_contracts.py`.
  - AC: checkpoint file exists; payload contains required keys with expected shapes/dtypes; clear failure output.
  - Verify:
    - `pytest -m integration -v tests/integration/data_contracts/test_boundary_payload_contracts.py`
  - Files:
    - `tests/integration/data_contracts/test_boundary_payload_contracts.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: only “file exists” (rejected: too low signal)

- [x] Implement `tests/integration/data_contracts/test_persistence_contracts.py`.
  - AC: resume contracts: `resume_from` advances start step correctly; outputs match continuation; invalid checkpoint fails clearly.
  - Verify:
    - `pytest -m integration -v tests/integration/data_contracts/test_persistence_contracts.py`
  - Files:
    - `tests/integration/data_contracts/test_persistence_contracts.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: keep single resume equivalence test (insufficient: no payload validation)

- [x] Implement `tests/e2e/data_contracts/test_end_to_end_output_sanity.py`.
  - AC: one minimal end-to-end run asserts output sanity via shared assertions; marked `e2e` and `slow`.
  - Verify:
    - `pytest -m e2e -v tests/e2e/data_contracts/test_end_to_end_output_sanity.py`
  - Files:
    - `tests/e2e/data_contracts/test_end_to_end_output_sanity.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: N/A

## 4) Missing core flow coverage

- [x] Add unit tests for `flowmh/kernels/mala.py:mala_step` (including PyTree positions).
  - AC: tests cover: step_size validation; proposed_position shape; finite log_alpha; PyTree flatten/unravel path.
  - Verify:
    - `pytest -q -m unit tests/unit/kernels/test_mala_step.py`
  - Files:
    - `tests/unit/kernels/test_mala_step.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: rely on integration tests only (rejected: kernel invariants need pinpoint failures)

- [x] Add unit tests for `flowmh/kernels/global_flow.py:global_flow_step` including `imh`.
  - AC: covers both `rwmh` and `imh`; asserts accept boolean is finite; output state consistency; regression for logdet sign if possible.
  - Verify:
    - `pytest -m \"unit and slow\" -v tests/unit/kernels/test_global_flow_step.py`
  - Files:
    - `tests/unit/kernels/test_global_flow_step.py`
  - Docs:
    - `docs/manifest/10_testing.md`
  - Alternatives: integration-only (rejected: too hard to debug failures)

- [x] Add unit CNF contract tests (`cnf_forward_and_logdet`, `cnf_inverse_and_logdet`).
  - AC: roundtrip within tolerance on minimal config; explicit logdet sign convention checks; cover `trace_estimator="exact"` at least.
  - Verify:
    - `pytest -m \"unit and slow\" -v tests/unit/flow/test_cnf_contracts.py`
  - Files:
    - `tests/unit/flow/test_cnf_contracts.py`
  - Docs:
    - `docs/manifest/10_testing.md`
    - `docs/manifest/03_decisions.md` (if we need to add Diffrax later for stability)
  - Alternatives: skip ODE correctness tests (rejected: high-risk numerical code)

## 4.1) Readability Refactors (No Behavior Changes)

- [x] Refactor integration sampler tests to use shared factories and explicit AAA comments.
  - AC: no assertion semantics changed; duplication reduced; Arrange/Act/Assert blocks obvious.
  - Verify:
    - `pytest -m integration -v`
    - `ruff check tests`
  - Files:
    - `tests/integration/sampler/test_run_mala_gaussian.py`
    - `tests/integration/sampler/test_run_mfm_gaussian.py`
    - `tests/integration/sampler/test_mfm_checkpoint_resume.py`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: keep inline per-test setup (rejected: high duplication, harder to evolve)

## 5) CI and guardrails

- [x] Add CI guardrail: PRs that change `tests/` structure must update `docs/implementation/00_status.md` and `docs/implementation/checklists/03_test_refactor.md`.
  - AC: GitHub Actions fails when `tests/**` paths change but required docs are not updated; passes otherwise.
  - Verify:
    - `python3 scripts/ci_guardrails.py --base HEAD --worktree` (local smoke)
  - Files:
    - `.github/workflows/ci.yml` and/or a script under `scripts/`
  - Docs:
    - `docs/manifest/11_ci.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: rely on review discipline (rejected: too easy to miss)
