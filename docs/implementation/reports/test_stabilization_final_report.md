# Test Stabilization Final Report

Date: 2026-02-09

Scope:
- `flowmh/` library + pytest suite under `tests/` (unit/integration/e2e + diagnostics/data_contracts)
- stabilization focus: post-governance repeated-run confidence for diagnostics threshold gates (`ESS`/`KSD`/`MMD`)

## What was failing

- No active failing tests in the stabilization baseline.
- Risk cluster targeted in this packet: potential flake/regression risk in diagnostics threshold gates used for release readiness.

## Root causes

- N/A for red failures.
- Confidence gap (not functional failure): threshold tests had single-pass proof, but release confidence required repeated deterministic evidence.

## Fixes applied

- No production-code or test-code behavior changes were required.
- Executed and recorded repeated-run stabilization evidence for diagnostics thresholds.
- Updated stabilization checklist/report and execution tracking artifacts.

## Contract changes (thresholds/fields/ranges)

- None.
- No threshold values were changed and no assertions were weakened.

## Environment and artifacts

- OS: `Darwin 25.3.0` (`arm64`)
- Python: `3.12.6`
- Dependency/runtime posture:
  - editable install + repo-local toolchain
  - no lockfile changes in this packet
- Artifact/log posture:
  - local command outputs captured via run log entries in `docs/implementation/03_worklog.md`
  - guardrails check: `python3 scripts/ci_guardrails.py --base HEAD --worktree` -> `[guardrails] OK`

## Test command map (current)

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

# diagnostics threshold gates
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

## Verification Evidence (No Flakes)

Baseline signal:
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m "unit and not slow" -q` -> passed (`27 passed`)
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/data_contracts` -> passed (`12 passed`)
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q` -> passed (`30 passed`)
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -v` -> passed (`11 passed`, `33 deselected`)
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -v` -> passed (`3 passed`, `41 deselected`)

Flake-proof reruns:
- Unit suite:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q` -> passed 3/3
- Diagnostics integration module:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py` -> passed 3/3
- High-risk diagnostics threshold test:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py::test_mfm_outputs__seed0__meets_threshold_policy` -> passed 5/5

Warnings observed:
- JAX deprecation warning (`jax_pmap_shmap_merge`) surfaced during pytest runs; no functional failures were associated with this warning in the current packet.

## Remaining gated tests (if any)

- None.
- Unit/integration/e2e suites and diagnostics threshold tests run locally without external service dependencies.
