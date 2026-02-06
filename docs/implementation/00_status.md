# Test Stabilization Status

## Current

- Status: in_progress
- Goal: clean, stable, meaningful green for unit/integration/e2e + data contracts (zero flakes).

## Commands

- unit:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m unit -q`
- unit data contracts:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/unit/data_contracts`
- integration:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m integration -q`
- e2e:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m e2e -q`
- all:
  - `scripts/test.sh -q`

## Next

- Write the final report: `docs/implementation/reports/test_stabilization_final_report.md`.
