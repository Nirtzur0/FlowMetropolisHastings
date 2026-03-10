# Checklist: Release Readiness (Prompt-11)

## Scope & State

- Appetite: **medium**
- State: **downhill**

## Release Gate Checklist

- [x] Distribution policy boundary is explicitly documented.
  - AC: release channel policy (GitHub-only vs package-index) is unambiguous in release and deployment docs.
  - Verify: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`
  - Files: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`
  - Alternatives: immediate package-index expansion vs explicit defer policy

- [x] Deferred-policy metadata consistency/freshness guardrail passes.
  - AC: deferred package-index metadata (`Owner`, `Trigger`, `Review date`) stays synchronized across canonical governance docs and review date is not stale at guardrail evaluation time.
  - Verify: `python3 scripts/ci_guardrails.py --metadata-only`
  - Files: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`
  - Docs: `docs/reference/release_workflow.md`, `docs/manifest/11_ci.md`
  - Alternatives: manual consistency checks in periodic docs-only packets.

- [x] Prompt-routing anti-loop guardrail passes.
  - AC: `(recommended now)` prompt IDs are blocked when they repeat inside the configured recent-completed packet window.
  - Verify: `python3 scripts/ci_guardrails.py --routing-only`
  - Files: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`, `docs/manifest/11_ci.md`
  - Alternatives: manual reroute-loop checks in prompt-planning docs.

- [x] Post-B21 governance/docs bridge synchronization is complete.
  - AC: release-governance references remain internally consistent after the non-repeating bridge packet.
  - Verify: cross-doc review of `docs/reference/release_workflow.md`, this checklist, and `docs/manifest/11_ci.md`.
  - Files: `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`
  - Alternatives: rely on pre-bridge wording without bounded sync pass.

- [x] Version bump policy applied to planned release.
  - AC: Version change follows `docs/reference/versioning_policy.md`.
  - Verify: Manual check of version plan + changelog entry + RC packet.
  - Files: `pyproject.toml`, `CHANGELOG.md`
  - Docs: `docs/reference/versioning_policy.md`, `docs/how_to/upgrade_notes_rc_2026-02-08.md`
  - Decision: keep `pyproject.toml` at `0.1.0` until tag cut; planned release candidate version is `v0.2.0-rc1` and first stable target is `v0.2.0`.
  - Alternatives: N/A

- [x] Changelog updated for release candidate.
  - AC: `CHANGELOG.md` has accurate release notes and migration impact summary.
  - Verify: Manual review + link checks + RC-plan note present.
  - Files: `CHANGELOG.md`
  - Docs: `docs/how_to/upgrade_notes_rc_2026-02-08.md`
  - Alternatives: N/A

- [x] Upgrade notes prepared.
  - AC: release-specific upgrade notes are filled from template.
  - Verify: Manual review.
  - Files: `docs/how_to/upgrade_notes_rc_2026-02-08.md`
  - Docs: `docs/how_to/upgrade_notes_template.md`
  - Alternatives: N/A

- [x] CI quality gates green on release commit.
  - AC: lint/format/typecheck/tests pass on release candidate.
  - Verify: `.github/workflows/ci.yml` run status + local equivalent command run.
  - Files: `.github/workflows/ci.yml`
  - Docs: `docs/reference/release_workflow.md`, `docs/manifest/11_ci.md`
  - Alternatives: N/A

- [x] Diagnostics threshold gates pass for release candidate.
  - AC: release-facing ESS/KSD/MMD threshold checks pass on canonical deterministic paths.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py`.
  - Files: `tests/unit/tempering/test_ess.py`, `tests/integration/diagnostics/test_paper_parity_metrics.py`
  - Docs: `docs/manifest/10_testing.md`, `docs/manifest/09_runbook.md`, `docs/how_to/interpret_outputs.md`
  - Alternatives: qualitative-only parity checks without explicit numeric bounds.

- [x] Artifact compatibility gates pass for release candidate.
  - AC: release-facing artifact compatibility contracts (schema-version gate + additive field/key tolerance) pass on canonical deterministic paths.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/artifacts/test_schemas.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable`.
  - Files: `tests/unit/artifacts/test_schemas.py`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`
  - Docs: `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/manifest/10_testing.md`
  - Alternatives: rely only on threshold-gate signals without artifact-evolution contract checks.

- [x] Checkpoint compatibility gates pass for release candidate.
  - AC: release-facing checkpoint compatibility contracts (`v1` envelope boundary + unsupported-version rejection + migration-hook contracts) pass on canonical deterministic paths.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__unsupported_schema_version__raises`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises`.
  - Files: `tests/integration/data_contracts/test_boundary_payload_contracts.py`, `tests/integration/data_contracts/test_persistence_contracts.py`
  - Docs: `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/manifest/10_testing.md`
  - Alternatives: rely on best-effort checkpoint compatibility with no explicit release gate checks.

- [x] Executed RC gate pass is recorded with command evidence.
  - AC: one concrete date-stamped run of the canonical release command set is captured with pass/fail summary.
  - Verify: `docs/reference/release_workflow.md` and this checklist contain matching execution evidence.
  - Files: `docs/reference/release_workflow.md`, `docs/implementation/03_worklog.md`
  - Docs: `CHANGELOG.md`
  - Alternatives: retain dry-run planning without executed command evidence.

- [x] RC evidence automation path is present in release workflow.
  - AC: release workflow uploads a canonical evidence artifact (`rc-evidence-*`) with gate logs + summary.
  - Verify: `.github/workflows/release.yml` plus `docs/reference/release_workflow.md` artifact mapping notes.
  - Files: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/checklists/08_artifact_feature_alignment.md`
  - Alternatives: keep manual-only RC evidence packets.

- [x] Release-doc command-map consistency is synchronized after checkpoint-chain closure.
  - AC: release gate step IDs and evidence log names match across release workflow, release-readiness checklist, and CI manifest.
  - Verify: cross-doc review of `docs/reference/release_workflow.md`, this checklist, and `docs/manifest/11_ci.md`.
  - Files: `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`
  - Alternatives: keep equivalent command intent with diverging naming conventions.

- [x] Threshold recalibration trigger/cadence is documented.
  - AC: ESS/KSD/MMD recalibration policy defines triggers and cadence for reviewing numeric thresholds.
  - Verify: `docs/manifest/10_testing.md` and `docs/reference/release_workflow.md` contain synchronized governance language.
  - Files: `docs/manifest/10_testing.md`, `docs/reference/release_workflow.md`
  - Docs: `docs/implementation/checklists/02_milestones.md`
  - Alternatives: keep static threshold values with no formal review policy.

- [x] Tag/release automation workflow status reviewed.
  - AC: explicit decision recorded: automated release workflow exists, or TODO accepted for manual release.
  - Verify: check `.github/workflows/*` for release workflow.
  - Files: `.github/workflows/`
  - Docs: `docs/reference/release_workflow.md`
  - Alternatives: manual release vs automated release workflow.

## RC Evidence Packet (2026-02-08, dry run)

- Planned tag: `v0.2.0-rc1` (no tag created in this packet).
- Planned stable target: `v0.2.0`.
- Evidence links:
  - `CHANGELOG.md` (`Unreleased` release-candidate planning note)
  - `docs/how_to/upgrade_notes_rc_2026-02-08.md`
  - `docs/reference/release_workflow.md` (distribution policy + governance metadata)

## RC Evidence Packet (2026-02-09, executed local gate pass)

- Candidate commit: `e0bfd66`
- Planned RC tag remains: `v0.2.0-rc1` (no tag created in this packet).
- Executed local release command set and outcomes:
  - `ruff check .` -> pass
  - `ruff format --check .` -> pass
  - `pyright` -> pass (`0 errors, 0 warnings`)
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q` -> pass (single JAX deprecation warning observed)
- Executed threshold-gate commands and outcomes:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band` -> pass
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py` -> pass
- Executed artifact-compatibility commands and outcomes:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/artifacts/test_schemas.py` -> pass
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable` -> pass
- Executed checkpoint-compatibility commands and outcomes:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py` -> pass
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__unsupported_schema_version__raises` -> pass
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises` -> pass
- Evidence links:
  - `docs/reference/release_workflow.md`
  - `docs/manifest/10_testing.md`
  - `docs/implementation/03_worklog.md`

## RC Evidence Automation (workflow path)

- Workflow artifact name pattern: `rc-evidence-${run_id}`.
- Canonical summary file: `rc_evidence_summary.md`.
- Canonical release-gate step IDs:
  - `threshold_gates`
  - `artifact_compatibility`
  - `checkpoint_compatibility`
- Evidence log files include:
  - `environment.txt`
  - `lint.txt`
  - `format.txt`
  - `typecheck.txt`
  - `tests.txt`
  - `threshold_unit_ess.txt`
  - `threshold_integration_diagnostics.txt`
  - `compatibility_unit_artifacts.txt`
  - `compatibility_e2e_artifacts.txt`
  - `checkpoint_boundary_contract.txt`
  - `checkpoint_unsupported_version.txt`
  - `checkpoint_migration_contracts.txt`
  - `build.txt`

## Blockers

- [x] Missing dedicated tag/release workflow automation. (resolved by `.github/workflows/release.yml`)
- [x] Missing repository `LICENSE` file. (resolved by `LICENSE`)

## Not now

- [ ] Automated package publication (for example PyPI) until distribution policy is explicitly expanded beyond GitHub-only.
  - Owner: release maintainer rotation (`maintainer` role).
  - Trigger: first approved package-index consumer requirement or explicit policy update in `docs/reference/release_workflow.md`.
  - Review date: 2026-03-15.
  - Last synchronized: 2026-02-09 (post-B22 metadata-freshness guardrail synchronization across release workflow + CI manifest).
  - Tracking links: `docs/implementation/checklists/08_artifact_feature_alignment.md` (O3), `docs/implementation/checklists/02_milestones.md` (policy-triggered packet).
