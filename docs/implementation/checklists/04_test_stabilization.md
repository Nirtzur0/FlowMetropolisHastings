# Checklist: Test Stabilization (04)

Objective: get the refactored test suite to a clean, stable, meaningful green state (zero flakes) and document any gating/requirements.

## Phase 0: Identify The Test Interface (No Code Changes)

- [x] Confirm test runner, CI command, markers, and environment needs.
  - AC: documented command map exists; markers list is accurate; no hidden external dependencies for unit/integration/e2e.
  - Verify:
    - `sed -n '1,120p' .github/workflows/ci.yml`
    - `rg -n "\\[tool\\.pytest\\.ini_options\\]" -n pyproject.toml && tail -n 30 pyproject.toml`
    - `pytest -q --collect-only`
  - Files: N/A
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
    - (if needed) `docs/manifest/10_testing.md`, `docs/manifest/11_ci.md`
  - Alternatives: N/A

Test command map (current):

```bash
# all
pytest

# unit (includes unit+slow)
pytest -m unit

# fast unit feedback
pytest -m "unit and not slow"

# unit data contracts
pytest -m unit tests/unit/data_contracts

# integration
pytest -m integration

# e2e
pytest -m e2e
```

## Phase 1: Establish Baseline Signal

- [x] Run fast unit suite and record failures (if any).
  - AC: baseline captured (pass/fail counts and top failure causes).
  - Verify:
    - `pytest -m "unit and not slow" -q`
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [x] Run unit data_contracts suite early and record failures (if any).
  - AC: baseline captured with actionable failure messages.
  - Verify:
    - `pytest -m unit -q tests/unit/data_contracts`
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [x] Run full unit suite (including unit+slow) and record failures (if any).
  - AC: unit suite baseline captured.
  - Verify:
    - `pytest -m unit -q`
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

## Phase 2: Debug Loop (If Any Failures)

- [ ] Bucket A: fix test infrastructure failures (imports/fixtures/markers/determinism).
  - AC: infra-related failures eliminated without weakening behavior checks.
  - Verify:
    - `pytest -m unit -q` (rerun)
  - Files: (list actual files changed)
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [ ] Bucket B: fix data contract violations (hard bounds first; minimize threshold changes).
  - AC: all contract tests pass; any threshold changes are documented and justified.
  - Verify:
    - `pytest -m unit -q tests/unit/data_contracts`
  - Files: (list actual files changed)
  - Docs:
    - `docs/manifest/10_testing.md` (if thresholds/policy documented there)
    - `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [ ] Bucket C: fix real behavioral mismatches (production bugs/spec drift).
  - AC: fix isolated; tests prove the intended behavior; no regressions.
  - Verify:
    - `pytest -m unit -q`
  - Files: (list actual files changed)
  - Docs:
    - `docs/manifest/03_decisions.md` (if policy-level decision)
    - `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [ ] Bucket D: de-brittle over-specified tests while keeping signal.
  - AC: tests assert stable behavior and invariants; failures are actionable.
  - Verify:
    - `pytest -m unit -q`
  - Files: (list actual files changed)
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

## Phase 3: Integration and E2E

- [x] Run integration suite; fix failures or gate behind explicit requirements.
  - AC: integration suite is green in supported env, or properly skipped with documented reasons.
  - Verify:
    - `pytest -m integration -v`
  - Files: (list actual files changed)
  - Docs:
    - `docs/manifest/10_testing.md` (if gating/requirements added)
    - `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [x] Run e2e suite; fix failures or gate behind explicit requirements.
  - AC: e2e suite is green for critical flow(s), or gated behind opt-in marker with docs.
  - Verify:
    - `pytest -m e2e -v`
  - Files: (list actual files changed)
  - Docs:
    - `docs/manifest/10_testing.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: N/A

## Phase 4: Flake Proof

- [x] Prove unit suite non-flaky (3 runs).
  - AC: `pytest -m unit` passes 3/3.
  - Verify:
    - `pytest -m unit -q` (x3)
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [x] Prove unit data_contracts non-flaky (3 runs).
  - AC: `pytest -m unit tests/unit/data_contracts` passes 3/3.
  - Verify:
    - `pytest -m unit -q tests/unit/data_contracts` (x3)
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

- [x] Prove previously failing test(s) non-flaky (5 runs).
  - AC: each previously failing test passes 5/5.
  - Verify:
    - `pytest -q <failing_test_path>::<test_name>` (x5)
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`
  - Alternatives: N/A

## Phase 5: Guardrails + Final Report

- [ ] Update CI guardrails: changes to tests/CI/runtime behavior require updating `docs/implementation/00_status.md` and this checklist.
  - AC: CI fails on PRs that modify `tests/`, `.github/workflows/`, or `flowmh/` without required docs updates.
  - Verify:
    - `python3 scripts/ci_guardrails.py --base HEAD --worktree`
  - Files: (list actual files changed)
  - Docs:
    - `docs/manifest/11_ci.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: manual review only (rejected)

- [ ] Write final stabilization report.
  - AC: report covers failures, root causes, fixes, gating, and run commands.
  - Verify: N/A
  - Files:
    - `docs/implementation/reports/test_stabilization_final_report.md`
  - Docs:
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Alternatives: N/A
