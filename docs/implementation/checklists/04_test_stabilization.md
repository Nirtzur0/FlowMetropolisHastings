# Checklist: Test Stabilization (04)

Objective: prove deterministic, non-flaky confidence for diagnostics threshold gates and keep suite-level green status after post-governance routing.

## Bet Tracking

- Appetite: **small**
- Now (active cluster): diagnostics threshold repeated-run confidence (`tests/integration/diagnostics/test_paper_parity_metrics.py`) -> **downhill**
- Not now:
  - artifact payload compatibility expansion (O2)
  - automated RC evidence capture from CI/release outputs (O4)

## Phase 0: Identify The Test Interface (No Code Changes)

- [x] Confirm test runner, markers, and local command map.
  - AC: command map is explicit and CI-compatible.
  - Verify:
    - `sed -n '1,120p' .github/workflows/ci.yml`
    - `rg -n "\[tool\.pytest\.ini_options\]" pyproject.toml`
    - `pytest -q --collect-only`
  - Files: N/A
  - Docs: `docs/implementation/03_worklog.md`

Test command map (current):

```bash
# all
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q

# unit
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q

# fast unit feedback
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m "unit and not slow" -q

# unit data contracts
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/data_contracts

# integration
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -v

# e2e
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -v
```

## Phase 1: Establish Baseline Signal

- [x] Run unit baseline commands.
  - AC: fast unit, data contracts, and full unit pass in baseline run.
  - Verify:
    - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m "unit and not slow" -q`
    - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/data_contracts`
    - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q`
  - Files: none
  - Docs: `docs/implementation/03_worklog.md`

- [x] Run integration and e2e suites once.
  - AC: integration and e2e are green in the supported local environment.
  - Verify:
    - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -v`
    - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -v`
  - Files: none
  - Docs: `docs/implementation/03_worklog.md`

## Phase 2: Debug Loop (If Any Failures)

- [x] Bucket A/B/C/D triage performed.
  - AC: no active failure clusters remained after baseline.
  - Verify:
    - baseline command set above (all pass)
  - Files: none
  - Docs: `docs/implementation/reports/test_stabilization_final_report.md`

## Phase 3: Flake Proof (O1 Confidence)

- [x] Prove unit suite non-flaky (3 runs).
  - AC: `pytest -m unit` passes 3/3.
  - Verify:
    - `for i in 1 2 3; do PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q; done`
  - Files: none
  - Docs: `docs/implementation/reports/test_stabilization_final_report.md`

- [x] Prove diagnostics integration suite non-flaky (3 runs).
  - AC: diagnostics integration module passes 3/3.
  - Verify:
    - `for i in 1 2 3; do PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py; done`
  - Files: none
  - Docs: `docs/implementation/reports/test_stabilization_final_report.md`

- [x] Prove high-risk threshold test non-flaky (5 runs).
  - AC: `test_mfm_outputs__seed0__meets_threshold_policy` passes 5/5.
  - Verify:
    - `for i in 1 2 3 4 5; do PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py::test_mfm_outputs__seed0__meets_threshold_policy; done`
  - Files: none
  - Docs: `docs/implementation/reports/test_stabilization_final_report.md`

## Phase 4: Guardrails + Final Report

- [x] Re-verify docs/CI guardrails for this packet.
  - AC: guardrail check passes in current worktree.
  - Verify:
    - `python3 scripts/ci_guardrails.py --base HEAD --worktree`
  - Files: none
  - Docs: `docs/implementation/03_worklog.md`

- [x] Update stabilization final report and project tracking docs.
  - AC: report includes baseline, root-cause summary, repeated-run evidence, and command map.
  - Verify: manual review
  - Files:
    - `docs/implementation/reports/test_stabilization_final_report.md`
    - `docs/implementation/00_status.md`
    - `docs/implementation/03_worklog.md`
  - Docs: N/A
