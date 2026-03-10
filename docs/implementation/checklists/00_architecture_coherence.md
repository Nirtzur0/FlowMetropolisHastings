# Checklist: Architecture Coherence (Prompt-04)

Date: 2026-02-08 (updated after follow-up packet)

## Scope & Readiness

- Appetite: **medium**
- Packet state: **downhill**
- Readiness verdict: **GO**

- [x] Scope is limited to docs architecture coherence and does not introduce code behavior changes.
  - AC: Architecture, contracts, and data-model docs reflect current repo reality with explicit TODOs for gaps.
  - Verify: Manual diff review of updated docs vs code paths.
  - Files: `docs/manifest/01_architecture.md`, `docs/manifest/04_api_contracts.md`, `docs/manifest/05_data_model.md`
  - Docs: `docs/implementation/reports/architecture_coherence_report.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

## C4 Coverage (L1/L2/L3 where used)

- [x] C4-1 System Context present with actors/boundaries.
- [x] C4-2 Containers present and mapped to repo paths.
- [x] C4-3 Components present for high-risk container(s) only.

## Runtime + Deployment Coverage

- [x] Runtime scenarios documented (including at least one failure path).
- [x] Deployment and trust boundaries documented.
- [x] Cross-cutting concepts captured.

## Docs Architecture vs Code Reality (Drift Diff)

- [x] Drift D1 resolved: outdated container naming replaced with current package boundaries.
  - Evidence: `docs/manifest/01_architecture.md`.

- [x] Drift D2 resolved: manifest scope now explicitly marks CLI/artifact surfaces as deferred where not implemented.
  - Evidence: `docs/manifest/02_tech_stack.md`, `docs/manifest/08_deployment.md`, `docs/manifest/09_runbook.md`.

- [x] Drift D3 resolved: canonical lint command scope hardened for submodule-enabled workspace.
  - Evidence: `pyproject.toml` Ruff exclude includes `project-prompts`; `ruff check .` and `ruff format --check .` pass.

- [x] Drift D4 resolved: architecture coherence artifacts exist and are linked.
  - Evidence: `docs/implementation/checklists/00_architecture_coherence.md`, `docs/implementation/reports/architecture_coherence_report.md`.

## Invariants + Verification Commands

- [x] Invariant I1: Public sampler APIs remain stable and documented.
  - Verify: `pyright`
  - Result: pass

- [x] Invariant I2: Core sampling and resume behavior remain green.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q`
  - Result: pass (plugin-autoload issue is environment-specific; see troubleshooting)

- [x] Invariant I3: Repo-owned Python code passes lint/format checks.
  - Verify: `ruff check .` and `ruff format --check .`
  - Result: pass

- [x] Invariant I4: Canonical CI lint command has stable local semantics with submodules.
  - Verify: `ruff check .` and `ruff format --check .`
  - Result: pass

## Now / Not now

### Now

- [x] N1: Reconcile docs that implied implemented CLI/artifact pipeline with current code reality.
- [x] N2: Define submodule-safe lint command scope.
- [x] N3: Keep milestones linked to architecture drift actions in `docs/implementation/checklists/02_milestones.md`.

### Not now

- [ ] NN1: Implement full CLI + artifact schema/export subsystem.
- [ ] NN2: Add first-class runtime metrics/logging sink integration.
- [ ] NN3: Replace pickle checkpoint format with safer schema-backed serialization.

## Blockers / TODOs

- [x] B1: Decide whether to implement CLI/artifact scope now or explicitly defer in manifests. (Decision: deferred and documented)
- [ ] B2: Add release automation + legal baseline (`LICENSE` and release workflow).
- [x] B3: Update milestone checklist packets so architecture/alignment corrections are schedulable.
