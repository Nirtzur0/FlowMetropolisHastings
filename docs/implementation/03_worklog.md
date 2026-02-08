# Worklog (Append-Only)

## 2026-02-06

- Created the required docs scaffolding under `docs/` for a library-first MFM implementation.
- Drafted Deliverables 1-6 in `docs/implementation/reports/project_plan.md`.
- Added library scaffolding (`pyproject.toml`, `flowmh/`, `tests/`) and GitHub Actions CI.
- Implemented a minimal end-to-end sampler vertical slice: MALA on a standard Gaussian with tests.
- Implemented the MFM core loop:
  - CNF vector field model (Flax) and flow matching training step (Optax)
  - Global flow-informed MH kernel (RWMH + IMH variants) with log-space acceptance
  - ESS-based tempering schedule
  - Checkpoint/resume (pickle) with deterministic equivalence test
- Added a minimal constrained-parameter path:
  - Softplus transform (R -> (0, inf))
  - Change-of-variables `TransformedTarget` wrapper
  - Unit tests for round-trip + log-Jacobian correctness
- Refactor pass:
  - Consolidated all algorithm configs into `flowmh/config.py` (removed duplicated config classes across modules)
  - Added explicit subpackage `__init__.py` exports for `flowmh/flow`, `flowmh/tempering`, `flowmh/diagnostics`, `flowmh/transforms`, `flowmh/checkpointing`
  - Fixed CNF log-det sign convention and updated the global flow-informed MH acceptance accordingly

Verify:

```bash
python3 -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pyright
pytest -q
```

Next:

- Add docs/CI guardrail enforcement script for `docs/implementation/*` updates.
- Implement constrained transforms (positive, simplex) + tests.
- Add CLI + artifact schemas.

## 2026-02-06 (Test Audit)

- Audited the current pytest suite and production modules it touches; documented core sampling/tempering/transform flows and concrete coverage gaps in `docs/implementation/reports/test_landscape.md`.

Next:

- Produce Deliverable 2: `docs/implementation/reports/test_architecture_plan.md` (folder tree + responsibilities + old->new mapping + fixture/marker strategy).

## 2026-02-06 (Test Architecture Plan)

- Defined the target test suite architecture (unit/integration/e2e + helpers) and the required `data_contracts/` modules across layers in `docs/implementation/reports/test_architecture_plan.md`.
- Created the execution checklist for Deliverable 3 in `docs/implementation/checklists/03_test_refactor.md` (per-file tasks with AC/Verify/Docs).
- Updated testing/CI conventions to align with marker-based suite selection.

Next:

- Start Deliverable 3, Commit 1: scaffolding + moves only (no semantic changes), then run `pytest -q` and `pytest -q --collect-only`.

## 2026-02-06 (Test Refactor: Commit 1)

- Implemented test suite scaffolding and moved the existing flat tests into `tests/unit/` and `tests/integration/`, adding marker-based suite selection (`unit`, `integration`, `slow`) and registering markers in pytest config.
- Verified suite selection:
  - `pytest -q -m unit`
  - `pytest -m integration -v`
  - `pytest`

Next:

- Introduce `tests/helpers/assertions.py` and `tests/helpers/factories.py`, then add the required `data_contracts/` modules (unit/integration/e2e).

## 2026-02-06 (Test Refactor: Commit 2)

- Added shared debug-first assertion helpers in `tests/helpers/assertions.py` and domain setup factories in `tests/helpers/factories.py`.
- Implemented the required unit-level `data_contracts/` suite under `tests/unit/data_contracts/` using the shared assertion helpers.
- Verified:
  - `pytest -q -m unit`
  - `pytest -m integration -v`
  - `ruff check tests`
  - `pyright tests`

Next:

- Implement required integration and e2e `data_contracts/` suites; then add missing core-flow unit coverage for kernels/CNF/global `imh`.

## 2026-02-06 (Test Refactor: Commit 3)

- Implemented the required integration `data_contracts/` modules validating checkpoint payload contracts and resume/persistence behavior.
- Implemented the required e2e `data_contracts/` sanity check for end-to-end MFM output artifacts (ranges + missingness + required fields).
- Verified:
  - `pytest -m integration -v`
  - `pytest -m e2e -v`
  - `ruff check tests`

Next:

- Add missing core-flow unit tests for `mala_step`, `global_flow_step` (including `imh`), and CNF forward/inverse/logdet contracts.

## 2026-02-06 (Test Refactor: Commit 4)

- Added missing core-flow unit tests:
  - MALA kernel invariants and PyTree support (`tests/unit/kernels/test_mala_step.py`)
  - CNF forward/inverse/logdet contracts with a closed-form dummy vector field (`tests/unit/flow/test_cnf_contracts.py`)
  - Global flow MH IMH path acceptance contract on a standard normal target (`tests/unit/kernels/test_global_flow_step.py`)
- Updated `flowmh/kernels/mala.py` type hints to reflect the documented PyTree support (no behavior change).
- Verified:
  - `pytest -q -m "unit and not slow"`
  - `pytest -m "unit and slow" -v`
  - `ruff check .`
  - `pyright`

Next:

- Rewrite/refactor integration tests to use factories + shared assertions (reduce duplication, clearer AAA), and then implement CI guardrail enforcement for test-structure changes.

## 2026-02-06 (Test Refactor: Commit 5)

- Refactored integration sampler tests to use shared factories and explicit Arrange/Act/Assert sections (no behavioral changes).
- Added CI guardrail enforcement via `scripts/ci_guardrails.py` and a workflow step in `.github/workflows/ci.yml` (PR-only).

Next:

- Re-run the full CI-equivalent command set locally (`ruff`, `pyright`, `pytest`) and decide whether to further split CI into unit/integration/e2e jobs.

## 2026-02-06 (Test Stabilization: Baseline)

- Phase 0: confirmed CI runs `pytest` on Python 3.11 via `.github/workflows/ci.yml`; pytest markers configured in `pyproject.toml`.
- Phase 1 baseline runs:
  - `pytest -m "unit and not slow" -q` passed.
  - `pytest -m unit -q tests/unit/data_contracts` passed.
  - `pytest -m unit -q` passed.

Next:

- Run flake-proof repetitions (unit x3, unit data_contracts x3, previously failing e2e test x5), then run integration and e2e once and write `docs/implementation/reports/test_stabilization_final_report.md`.

## 2026-02-06 (Test Stabilization: Flake Proof + Suites)

- Flake proof:
  - Unit suite: `pytest -m unit -q` passed 3/3.
  - Unit data contracts: `pytest -m unit -q tests/unit/data_contracts` passed 3/3.
  - Previously failing e2e sanity test: passed 5/5.
- Suites:
  - Integration: `pytest -m integration -v` passed.
  - E2E: `pytest -m e2e -v` passed.

Next:

- Write `docs/implementation/reports/test_stabilization_final_report.md` and update guardrails to require this checklist on PRs touching tests/CI/runtime behavior.

## 2026-02-06 (Repo Cleanup: Remove `mfm/`)

- Removed the legacy paper-reproduction folder (`mfm/`) to keep the repository focused on the library and to avoid provenance/tooling issues from nested repos.
- Updated docs and README to remove references to an in-tree `mfm/` folder and captured the decision as an ADR.

Verified:

```bash
ruff check .
ruff format --check .
pyright
pytest -q
```

Next:

- Continue Deliverable 3 checklist execution (cleanup/guardrails completion) and proceed with the next algorithm milestone (simplex transform).
