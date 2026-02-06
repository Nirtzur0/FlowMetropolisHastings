# Test Stabilization Final Report

## What was failing

1. Running `pytest` without disabling third-party plugin autoload could fail on some machines due to globally installed plugins.
2. `MALAKernel` could produce non-finite proposals when gradients contained `Inf` (fallback handled `NaN` only).
3. `FlowProposal` log-density sign convention in the divergence-integral path was inconsistent with the continuity equation when integrating backward (`t=1 -> 0`).

## Root causes

- Test harness: pytest loads entrypoint plugins from the global Python environment unless `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is set.
- Kernel numerical safety: gradient validity checks used `torch.isnan(...)` instead of `torch.isfinite(...)`.
- Flow density math: the backward-time integral accumulation (`dt < 0`) was being combined with the base density with the wrong sign.

## Fixes applied

- Hermetic test entrypoint and documentation:
  - Canonical runner: `scripts/test.sh` (exports `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`).
  - Marker taxonomy and command map documented in `docs/manifest/10_testing.md`.
- Production bug fixes:
  - `diffmcmc/core/kernels.py`: treat `Inf` gradients as invalid and fall back to zero gradients in `MALAKernel`.
  - `diffmcmc/proposal/flow.py`: correct sign when combining `log_prob_z` with the accumulated divergence integral for backward integration.
- Test suite refactor:
  - Organized tests into `tests/unit`, `tests/integration`, `tests/e2e`, with reusable helpers under `tests/helpers`.
  - Added first-class data contract tests under `tests/**/data_contracts`.

## Contract changes (thresholds/fields/ranges)

- No threshold loosening was required.
- Added explicit contracts for:
  - required `stats` keys returned by `DiffusionMH.run`
  - non-finite “missingness” (NaN/Inf) rate of chains and log-prob outputs must be 0 on happy paths
  - acceptance rates must be in `[0, 1]`
  - chain shape invariants

## How to run

Always disable third-party plugin autoload:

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

## Remaining gated tests (if any)

- None. All `unit`, `integration`, and `e2e` tests pass in the current supported environment (CPU only, no external services).
