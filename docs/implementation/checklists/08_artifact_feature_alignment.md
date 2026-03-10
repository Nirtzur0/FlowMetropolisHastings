# Checklist: Artifact -> Feature Alignment Gate (Prompt-15)

Date: 2026-02-09 (post-B18 artifact-feature alignment refresh packet)

## Verdict

- **ALIGNED_WITH_GAPS**
- Load-bearing artifacts are aligned with implemented/runtime-verified feature surfaces.
- Remaining gaps are explicitly deferred (`O3`) or operational reroute maintenance (`O5`).

## Corrective Outcomes

- [x] C1: Initialize canonical artifact store and inventory load-bearing artifacts.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `docs/artifacts/README.md`, `docs/artifacts/index.json`
  - Acceptance signal: artifact index exists with stable IDs and evidence metadata.
  - Verification method: `docs check`

- [x] C2: Finalize release distribution policy boundary and synchronize workflow/docs.
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`, `.github/workflows/release.yml`, `docs/implementation/checklists/06_release_readiness.md`
  - Acceptance signal: one explicit distribution policy with no unresolved ambiguity.
  - Verification method: `docs check`

- [x] C3: Enforce artifact-gated promotion rule for deferred CLI/artifact subsystem.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `docs/implementation/checklists/02_milestones.md`, `docs/manifest/05_data_model.md`, `docs/reference/data_formats.md`
  - Acceptance signal: deferred-surface promotion requires explicit artifact-alignment pass criteria.
  - Verification method: `docs check`

- [x] C4: Reconcile observability/interpretation docs with implemented signal boundaries.
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `docs/manifest/07_observability.md`, `docs/how_to/interpret_outputs.md`, `docs/manifest/09_runbook.md`
  - Acceptance signal: each documented signal maps to source-path evidence or deferred milestone tag.
  - Verification method: `contract`

- [x] C5: Synchronize release-governance evidence with artifact-backed quality policy.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `docs/implementation/checklists/06_release_readiness.md`, `docs/reference/release_workflow.md`, `docs/manifest/10_testing.md`
  - Acceptance signal: executed RC gate evidence and threshold recalibration policy are documented and cross-linked.
  - Verification method: `docs check`

- [x] C6: Close checkpoint compatibility/versioning alignment across runtime, contracts, and release evidence.
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `flowmh/checkpointing/pickle_ckpt.py`, `tests/integration/data_contracts/test_boundary_payload_contracts.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `.github/workflows/release.yml`, `docs/reference/data_formats.md`
  - Acceptance signal: checkpoint `v1` envelope boundary, unsupported-version rejection, and migration-hook contracts are tested and captured by release evidence logs.
  - Verification method: `integration`

- [x] C7: Refresh artifact-feature alignment matrix after B18 closure.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`
  - Acceptance signal: matrix and routing reflect B18 closure and current residual deferred scope.
  - Verification method: `docs check`
  - Status note: completed in this Prompt-15 packet.

## Opportunity Outcomes

- [x] O1: Expand diagnostics parity/stability confidence envelope for release candidates.
  - Owner type: contributor
  - Effort: M
  - Target files/areas: `tests/integration/diagnostics/`, `docs/implementation/checklists/04_test_stabilization.md`, `docs/implementation/reports/test_stabilization_final_report.md`
  - Acceptance signal: deterministic diagnostics threshold tests are re-run with repeated-pass evidence suitable for release packet confidence.
  - Verification method: `integration`
  - Status note: completed in Prompt-10 stabilization confidence rerun packet.

- [x] O2: Expand artifact payload compatibility contracts beyond current MVP schema checks.
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `tests/e2e/data_contracts/`, `tests/unit/artifacts/`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`
  - Acceptance signal: schema evolution/compatibility expectations are encoded in tests and referenced in data-format policy.
  - Verification method: `contract`
  - Status note: completed in Prompt-09 packet.

- [ ] O3: Add package-index publish automation packet (if policy chooses package-index).
  - Owner type: maintainer
  - Effort: M
  - Target files/areas: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`
  - Acceptance signal: trusted publishing path is documented and executable for a tagged release.
  - Verification method: `docs check`
  - Status note: deferred while distribution policy remains GitHub-only.
  - Trigger: first approved package-index consumer requirement or explicit policy update in `docs/reference/release_workflow.md`.
  - Governance: owner is release maintainer rotation (`maintainer` role); next review date 2026-03-15.

- [x] O4: Automate release-candidate evidence capture from CI/release workflow runs.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`
  - Acceptance signal: RC evidence packet can reference one canonical CI artifact/output location instead of manual command transcription.
  - Verification method: `docs check`
  - Status note: completed in Prompt-02 packet via `rc-evidence-${run_id}` artifact upload + `rc_evidence_summary.md`.

- [x] O5: Refresh repo-audit reroute map to prevent prompt-repeat loops after post-B18 closure.
  - Owner type: maintainer
  - Effort: S
  - Target files/areas: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`
  - Acceptance signal: prompt selection map is refreshed with explicit loop-guard evidence and a non-repeating next packet.
  - Verification method: `docs check`
  - Status note: completed in Prompt-07 post-B18 reroute refresh packet.
