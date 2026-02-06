# Test Stabilization Checklist

This checklist tracks the work required to reach a clean, stable, meaningful green state.

## Phase 0 - Identify the Test Interface

- [x] Identify test runner, markers, and command map
  - AC: `docs/manifest/10_testing.md` documents runner, markers, and commands for unit/integration/e2e/all.
  - Verify: N/A (documentation task)
  - Files: `pytest.ini`, `scripts/test.sh`
  - Docs: `docs/manifest/10_testing.md`, `docs/manifest/03_decisions.md`

- [x] Identify CI mapping (or document absence)
  - AC: CI config is documented, or absence is explicitly recorded.
  - Verify: N/A
  - Files: N/A
  - Docs: `docs/manifest/11_ci.md`

## Phase 1 - Establish a Baseline Signal

- [x] Run unit suite once (baseline)
  - AC: unit suite passes; failures are triaged into buckets.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m unit -q`
  - Files: (none expected)
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`

- [x] Run unit data contracts once (baseline)
  - AC: unit data contract suite passes or failures are triaged as contract violations.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/unit/data_contracts`
  - Files: (none expected)
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`

## Phase 2 - Debug Loop Until Green

- [ ] Fix Bucket A issues (infra/determinism/plugins/fixtures)
  - AC: no infra failures; deterministic execution (no flakes).
  - Verify: rerun affected test(s) 5x + unit suite 1x
  - Files: varies
  - Docs: `docs/implementation/03_worklog.md`, `docs/manifest/03_decisions.md` (if policy changes)

- [ ] Fix Bucket B issues (contract violations)
  - AC: hard bounds never violated; soft thresholds justified and documented if changed.
  - Verify: rerun failing contract test(s) 5x + `tests/unit/data_contracts` 1x
  - Files: varies
  - Docs: `docs/implementation/03_worklog.md`, `docs/manifest/03_decisions.md` (if thresholds/policies change)

- [ ] Fix Bucket C issues (behavioral bugs)
  - AC: production behavior matches intended contracts; tests prove fix.
  - Verify: rerun failing test(s) 5x + impacted suites
  - Files: varies
  - Docs: `docs/implementation/03_worklog.md`

- [ ] Fix Bucket D issues (brittle/overspecified tests)
  - AC: tests assert stable behavior, not internals; failures are actionable.
  - Verify: rerun affected test(s) 5x
  - Files: varies
  - Docs: `docs/implementation/03_worklog.md`

## Phase 3 - Final Verification (Zero Flakes)

- [x] Unit suite flake proof (3 runs)
  - AC: `-m unit` passes 3 consecutive runs.
  - Verify: run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m unit -q` 3x
  - Files: (none expected)
  - Docs: `docs/implementation/03_worklog.md`

- [x] Unit data contracts flake proof (3 runs)
  - AC: `tests/unit/data_contracts` passes 3 consecutive runs.
  - Verify: run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/unit/data_contracts` 3x
  - Files: (none expected)
  - Docs: `docs/implementation/03_worklog.md`

- [x] Integration suite passes (or documented skips)
  - AC: `-m integration` passes; any skips have markers + reasons.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m integration -q`
  - Files: varies
  - Docs: `docs/implementation/03_worklog.md`, `docs/manifest/10_testing.md`

- [x] E2E suite passes (or documented gating)
  - AC: `-m e2e` passes; any gating documented.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m e2e -q`
  - Files: varies
  - Docs: `docs/implementation/03_worklog.md`, `docs/manifest/10_testing.md`

- [x] Write final stabilization report
  - AC: report exists at `docs/implementation/reports/test_stabilization_final_report.md`.
  - Verify: N/A
  - Files: `docs/implementation/reports/test_stabilization_final_report.md`
  - Docs: `docs/implementation/reports/test_stabilization_final_report.md`
