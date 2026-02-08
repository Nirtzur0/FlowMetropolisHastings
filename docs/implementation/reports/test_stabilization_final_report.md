# Test Stabilization Final Report

Date: 2026-02-06

Scope: `flowmh/` library + pytest suite under `tests/` (unit/integration/e2e + data_contracts).

## What was failing

- Previously observed during refactor: e2e sanity contract check failed because accept-rate arrays can be all-NaN by design on steps where that move type is not executed (e.g., global-only steps set `local_accept_rate` to NaN).

## Root causes

- Contract helper `assert_in_range(..., allow_nan=True)` still raised when *all* values were non-finite (it filtered to empty finite set and failed).
- This was a mismatch between the contract’s intent (allow NaNs) and helper implementation.

## Fixes applied

- Updated contract helper to treat “all NaN/inf” as acceptable when `allow_nan=True`:
  - `tests/helpers/assertions.py`

## Contract changes (thresholds/fields/ranges)

- No thresholds were widened.
- Policy clarification implemented in code: `allow_nan=True` means “skip range enforcement if no finite values exist”.

## How to run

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

## Remaining gated tests (if any)

- None. Current integration and e2e suites run without external services (no DB/network) and pass in the intended local environment.

## Verification Evidence (No Flakes)

- Unit suite:
  - `pytest -m unit -q` passed 3/3
- Unit data contracts:
  - `pytest -m unit -q tests/unit/data_contracts` passed 3/3
- Previously failing e2e test:
  - `pytest -q tests/e2e/data_contracts/test_end_to_end_output_sanity.py::test_end_to_end_mfm_output__sane_ranges_and_missingness` passed 5/5
- Integration suite:
  - `pytest -m integration -v` passed
- E2E suite:
  - `pytest -m e2e -v` passed

