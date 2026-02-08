# Status

This file is the always-current snapshot of project execution.

## Current State

- [x] Docs system created (manifest + implementation scaffolding)
- [x] Deliverables 1-6 drafted in `docs/implementation/reports/project_plan.md`
- [x] Deliverable 1 (test audit): `docs/implementation/reports/test_landscape.md`
- [x] Deliverable 2 (test architecture plan): `docs/implementation/reports/test_architecture_plan.md`
- [ ] Deliverable 3 (test refactor execution): `docs/implementation/checklists/03_test_refactor.md`
- [x] Code scaffolding (package + CI + tests)
- [x] Repo cleanup: removed legacy paper-reproduction folder (`mfm/`)
- [x] MVP vertical slices:
  - [x] Local MALA (Gaussian sanity + determinism)
  - [x] MFM core loop (flow training + global flow-informed MH + ESS tempering + checkpoint/resume)
- [x] Constrained transform (partial): positive reals via softplus + change-of-variables wrapper

## In Progress

- [ ] Deliverable 3 (test refactor): commit 5 in progress (rewrite/cleanup + CI guardrails)
- [x] Test stabilization (04): unit/integration/e2e green + flake proof completed (see `docs/implementation/reports/test_stabilization_final_report.md`)

## Next

- [ ] Execute Deliverable 3 checklist (moves -> rewrites -> helpers -> coverage -> cleanup)
- [ ] Add docs/CI guardrail enforcement script (policy exists in `docs/manifest/11_ci.md`)
- [ ] Constrained transform: simplex (stick-breaking) + tests
- [ ] CLI + artifact schemas + e2e CLI tests

## Notes

- Test suites can be selected with markers. For fast iteration, prefer `pytest -m "unit and not slow"`.

## Blocked

- None

## How To Verify (Planned)

Current:

```bash
python3 -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pyright
pytest

# suite selection
pytest -m "unit and not slow"
pytest -m integration
pytest -m e2e
```
