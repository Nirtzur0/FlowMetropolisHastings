# Worklog

## 2026-02-06

- Initialized test stabilization documentation structure (`docs/*`) and documented the test command map and marker taxonomy.
- Baseline runs:
  - Unit: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m unit -q` -> 42 passed (16 deselected) with expected inference-mode warnings.
  - Unit data contracts: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/unit/data_contracts` -> 8 passed.
- Flake proof:
  - Unit reruns (2 additional): all passed (3/3 total).
  - Unit data_contracts reruns (2 additional): all passed (3/3 total).
- Previously failing tests rerun 5x:
  - `tests/unit/core/test_kernels_mala.py::test_malakernel_propose__nan_gradients__falls_back_to_zero_grad_and_stays_finite` -> 5/5 passed.
  - `tests/unit/proposal/test_flowproposal_log_prob_contracts.py::test_flowproposal_log_prob_exact__linear_velocity__matches_continuity_equation_sign_convention` -> 5/5 passed.
- Integration: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m integration -q` -> 14 passed.
- E2E: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m e2e -q` -> 2 passed.
- Full suite: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q` -> 58 passed.
- Next: write final stabilization report.
