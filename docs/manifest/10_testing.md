# Testing Strategy

## Test Pyramid

- Unit tests:
  - acceptance logic in log space
  - kernel transitions satisfy invariants on simple targets
  - transform Jacobian corrections
  - ESS tempering monotonicity and stability
- Contract tests (data contracts):
  - required fields
  - missingness thresholds (NaN/inf rate)
  - value ranges and domain constraints
  - allowed categories/enums (where applicable)
  - shape/uniqueness/integrity
- Integration tests:
  - end-to-end MFM run on toy targets (Gaussian, mixture)
  - checkpoint/resume equivalence
  - determinism with fixed PRNG seeds
- Smoke/perf tests:
  - short, time-bounded run to catch regressions

## Required Coverage

- Happy path + failure path + boundary conditions for:
  - local-only mode
  - global-only mode (where applicable)
  - tempering enabled/disabled
  - constrained parameter targets

## Test Layout (Target State)

Tests are organized under `tests/` by intent:

- `tests/unit/`: pure logic and invariants, fast feedback
- `tests/integration/`: multi-module orchestrations and filesystem boundaries
- `tests/e2e/`: minimal user-level flows (CLI/artifacts), very small count
- `tests/helpers/`: shared assertion helpers and small factories (no ad-hoc framework)

## Markers (Snake Case)

Markers are required for suite selection:

- `unit`
- `integration`
- `e2e`
- `slow` (compile/training heavy; used to keep default feedback fast)

## How To Run

```bash
# full suite
pytest

# fast feedback
pytest -m "unit and not slow"

# integration only
pytest -m integration

# e2e only
pytest -m e2e

# exclude slow tests (when slow is applied)
pytest -m "not slow"
```
