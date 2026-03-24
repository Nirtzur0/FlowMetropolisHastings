# Status

This file is the always-current snapshot of project execution.

## Objective Check (Current Packet)

- Intensity mode: `Standard`
- Objective: add a premium FlowMH logo and surface it on the repository front door without changing the repo's conservative evidence posture.
- This step advances objective by: giving FlowMH a compact visual identity that matches the repo's precision-first README and keeps branding fully repo-local and editable.
- Risks of misalignment: over-branding the project or introducing a flashy bitmap asset would make the repository feel more polished than its current evidence warrants and would be harder to maintain in git.

## Current State

- [x] CodeWiki-style explanation page added and linked from the docs front door.
  (`docs/explanation/understanding_flowmh.md`, `docs/INDEX.md`)
- [x] README rewritten as a practical, evidence-aware project front page.
  (`README.md`)
- [x] Apple-inspired repo logo added as a deterministic SVG and surfaced on the README front door.
  (`docs/assets/branding/flowmh-logo.svg`, `README.md`, `docs/manifest/03_decisions.md`)
- [x] Research-first audit packet completed with literature review, full audit report, and conservative claim rewrite.
  (`checkbox.md`, `docs/implementation/reports/repo_audit.md`, `docs/manifest/20_literature_review.md`, `docs/implementation/reports/20_literature_review_log.md`, `docs/implementation/checklists/20_literature_review.md`, `README.md`)
- [x] Internal paper benchmark substrate added for 4-mode, 16-mode, Allen-Cahn, and LGCP audit runs.
  (`flowmh/targets/paper.py`, `flowmh/targets/data/finpines.csv`, `flowmh/diagnostics/paper_benchmarks.py`, `scripts/run_paper_benchmarks.py`)
- [x] Math-contract coverage strengthened for non-trivial IMH/RWMH acceptance paths and paper targets.
  (`tests/unit/kernels/test_global_flow_step.py`, `tests/unit/targets/test_paper_targets.py`, `tests/integration/diagnostics/test_paper_benchmark_runner.py`)

- [x] Docs system created (manifest + implementation scaffolding)
- [x] Docs root locked with prompt-system mapping: `docs/.prompt_system.yml`
- [x] Prompt routing plan generated: `docs/implementation/reports/prompt_execution_plan.md`
- [x] Prompt-01 completed: core objective + PRD + acceptance checklist
  (`docs/manifest/00_overview.md`, `docs/implementation/reports/prd.md`, `docs/implementation/checklists/01_plan.md`)
- [x] Prompt-07 completed: repo audit checklist + Prompt-00 handoff mapping (`checkbox.md`)
- [x] Prompt-03 completed: alignment gate checklist/report with top-3 corrections
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-04 completed: architecture coherence loop with readiness verdict `GO_WITH_RISKS`
  (`docs/implementation/checklists/00_architecture_coherence.md`, `docs/implementation/reports/architecture_coherence_report.md`)
- [x] Prompt-11 completed: Diataxis + release-discipline docs baseline
  (`CHANGELOG.md`, `docs/getting_started/*`, `docs/how_to/*`, `docs/reference/*`, `docs/explanation/*`, `docs/implementation/checklists/06_release_readiness.md`)
- [x] Prompt-03 rerun completed for pre-release alignment gate
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-03 rerun completed again after Alignment Packet 1 (pre-release heuristic re-check)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Alignment follow-up Packet 1 completed (manifest scope alignment + lint command hardening)
  (`docs/manifest/02_tech_stack.md`, `docs/manifest/08_deployment.md`, `docs/manifest/09_runbook.md`, `docs/manifest/11_ci.md`, `pyproject.toml`)
- [x] Alignment follow-up Packet 2 completed (release automation + license baseline + docs sync)
  (`.github/workflows/release.yml`, `LICENSE`, `README.md`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`)
- [x] Prompt-03 rerun completed after Packet 2 with refreshed top corrective backlog
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-03 cool-down rerun completed (no change in alignment verdict/backlog)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-03 cool-down rerun #2 completed (no change in alignment verdict/backlog)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-03 cool-down rerun #3 completed after Prompt-14 (no change in alignment verdict/backlog)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-03 cool-down rerun #4 completed (no change in alignment verdict/backlog)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-03 cool-down rerun #5 completed (no change in alignment verdict/backlog)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`)
- [x] Prompt-07 rerun completed after CI/release changes to refresh repo-audit evidence
  (`checkbox.md`)
- [x] Prompt-07 cool-down rerun completed after latest Prompt-03 gate pass
  (`checkbox.md`)
- [x] Prompt-07 cool-down rerun #2 completed after latest Prompt-03 gate pass
  (`checkbox.md`)
- [x] Prompt-14 completed: improvement-direction discovery + bet checklist + milestone routing
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-15 completed: artifact-feature alignment gate + corrective/opportunity routing
  (`docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-11 targeted rerun completed for release-distribution policy boundary and artifact-promotion gate docs
  (`docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`)
- [x] Prompt-05 completed: onboarding-focused README refresh (non-repeating routing packet)
  (`README.md`)
- [x] Prompt-02 completed: contributor onboarding baseline packet (non-repeating routing packet)
  (`CONTRIBUTING.md`, `scripts/run_mfm_mixture_example.py`, `docs/INDEX.md`, `docs/manifest/09_runbook.md`, `docs/troubleshooting.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/checklists/03_improvement_bets.md`)
- [x] Prompt-02 completed: observability contract grounding packet (non-repeating routing packet)
  (`docs/manifest/07_observability.md`, `docs/how_to/interpret_outputs.md`, `docs/manifest/09_runbook.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/08_artifact_feature_alignment.md`)
- [x] Prompt-09 completed: artifact-backed diagnostics parity packet (non-repeating routing packet)
  (`tests/integration/diagnostics/test_paper_parity_metrics.py`, `docs/how_to/interpret_outputs.md`, `docs/manifest/07_observability.md`, `docs/manifest/09_runbook.md`, `docs/manifest/10_testing.md`, `docs/implementation/checklists/03_test_refactor.md`)
- [x] Prompt-02 completed: simplex constrained-transform packet (non-repeating routing packet)
  (`flowmh/transforms/stick_breaking.py`, `flowmh/transforms/__init__.py`, `tests/unit/transforms/test_stick_breaking_transform.py`, `tests/integration/transforms/test_simplex_target_mala.py`, `docs/manifest/04_api_contracts.md`, `docs/manifest/10_testing.md`)
- [x] Prompt-09 rerun completed: test-refactor closeout synchronization packet (non-repeating routing packet)
  (`docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`)
- [x] Prompt-02 completed: CLI artifact export packet (non-repeating routing packet)
  (`flowmh/cli.py`, `flowmh/artifacts/`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`, `docs/reference/cli.md`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/checklists/08_artifact_feature_alignment.md`)
- [x] Prompt-10 completed: CLI/artifact stabilization packet (non-repeating routing packet)
  (`docs/implementation/checklists/04_test_stabilization.md`, `docs/implementation/reports/test_stabilization_final_report.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`)
- [x] Prompt-11 completed: post-Milestone-3 docs/release synchronization packet (non-repeating routing packet)
  (`CHANGELOG.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/reference/release_workflow.md`, `docs/INDEX.md`, `docs/explanation/architecture.md`, `docs/explanation/design_decisions.md`, `docs/troubleshooting.md`, `docs/reference/versioning_policy.md`)
- [x] Prompt-15 completed: post-Milestone-3 artifact-feature alignment refresh (non-repeating routing packet)
  (`docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-prompt-15 alignment rerun with refreshed corrective mapping (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: release-governance closeout packet for RC evidence + deferred package-index metadata (non-repeating routing packet)
  (`docs/implementation/checklists/06_release_readiness.md`, `docs/reference/release_workflow.md`, `docs/how_to/upgrade_notes_template.md`, `docs/how_to/upgrade_notes_rc_2026-02-08.md`, `CHANGELOG.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: threshold-policy shaping rerun with new improvement bets + milestone routing (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-09 completed: threshold calibration + enforcement packet for ESS/KSD/MMD diagnostics (non-repeating routing packet)
  (`tests/unit/tempering/test_ess.py`, `tests/integration/diagnostics/test_paper_parity_metrics.py`, `docs/manifest/10_testing.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-threshold alignment closure packet with verdict `ALIGNED` (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: release-governance hardening packet with executed RC evidence + threshold recalibration governance (non-repeating routing packet)
  (`docs/implementation/checklists/06_release_readiness.md`, `docs/reference/release_workflow.md`, `docs/manifest/10_testing.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-15 completed: post-governance artifact-feature alignment refresh packet (non-repeating routing packet)
  (`docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-10 completed: diagnostics-threshold stabilization confidence rerun packet (non-repeating routing packet)
  (`docs/implementation/checklists/04_test_stabilization.md`, `docs/implementation/reports/test_stabilization_final_report.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: RC evidence capture automation packet (non-repeating routing packet)
  (`.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-09 completed: artifact payload compatibility contract expansion packet (non-repeating routing packet)
  (`flowmh/artifacts/schemas.py`, `tests/unit/artifacts/test_schemas.py`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/manifest/09_runbook.md`, `docs/manifest/10_testing.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-O2 alignment confirmation packet with verdict `ALIGNED` (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-O2 repo-audit reroute refresh packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: RC artifact-compatibility gate synchronization packet (non-repeating routing packet)
  (`.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: checkpoint compatibility/versioning direction lock packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: checkpoint version-tagged payload envelope implementation packet (non-repeating routing packet)
  (`flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_boundary_payload_contracts.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: checkpoint compatibility gate evidence integration packet (non-repeating routing packet)
  (`.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-B12/B13/B14/B15 alignment confirmation packet with verdict `ALIGNED` (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-15 completed: post-checkpoint-chain artifact/routing refresh packet (non-repeating routing packet)
  (`docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-checkpoint-chain reroute refresh packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: post-checkpoint-chain release-doc/readiness consistency refresh packet (non-repeating routing packet)
  (`docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-checkpoint-chain migration-direction framing packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: checkpoint migration/normalization hook implementation packet (non-repeating routing packet)
  (`flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/manifest/09_runbook.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-09 completed: migration contract-test coverage + release evidence mapping packet (non-repeating routing packet)
  (`tests/integration/data_contracts/test_persistence_contracts.py`, `.github/workflows/release.yml`, `docs/implementation/checklists/06_release_readiness.md`, `docs/reference/release_workflow.md`, `docs/manifest/09_runbook.md`, `docs/manifest/10_testing.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-B18 closure alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-15 completed: post-B18 artifact-feature alignment refresh packet (non-repeating routing packet)
  (`docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B18 reroute-map refresh packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-audit alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: deferred-distribution policy metadata consistency maintenance packet (non-repeating routing packet)
  (`docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-maintenance alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-maintenance improvement-direction reroute packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: deferred-policy metadata consistency guardrail implementation packet (`B19`) (non-repeating routing packet)
  (`scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-11 completed: post-B19 release-doc/readiness synchronization packet (non-repeating routing packet)
  (`docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-B19 alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: B21 routing anti-loop guardrail implementation packet (non-repeating routing packet)
  (`scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B21 reroute refresh packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-11 completed: post-B21 governance/docs non-repeating bridge packet (non-repeating routing packet)
  (`docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-03 completed: post-B21 reroute alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-B21 chain improvement-direction reroute packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: deferred-policy review-date freshness guardrail implementation packet (`B22`) (non-repeating routing packet)
  (`scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B22 reroute refresh and anti-loop bridge packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-B22 alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-B22 chain improvement-direction reroute packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: B23 checkpoint migrator registration API hardening packet (non-repeating routing packet)
  (`flowmh/checkpointing/pickle_ckpt.py`, `flowmh/checkpointing/__init__.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B23 reroute refresh and anti-loop bridge packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-B23 alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-B23 chain improvement-direction reroute packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: B24 non-identity checkpoint migration closure packet (non-repeating routing packet)
  (`flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B24 reroute refresh and anti-loop bridge packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-B24 alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-B24 chain improvement-direction reroute packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: B25 deterministic fallback contract packet (non-repeating routing packet)
  (`flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B25 reroute refresh and anti-loop bridge packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-B25 alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-14 completed: post-B25 chain improvement-direction reroute packet (non-repeating routing packet)
  (`docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-02 completed: B26 terminal-resume boundary contract packet (non-repeating routing packet)
  (`flowmh/sampler/mfm_sampler.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Prompt-07 completed: post-B26 reroute refresh and anti-loop bridge packet (non-repeating routing packet)
  (`checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/checklists/02_milestones.md`)
- [x] Prompt-03 completed: post-B26 alignment confirmation packet (non-repeating routing packet)
  (`docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/02_milestones.md`, `docs/implementation/reports/prompt_execution_plan.md`)
- [x] Artifact store initialized for load-bearing references
  (`docs/artifacts/README.md`, `docs/artifacts/index.json`)
- [x] Deliverables 1-6 drafted in `docs/implementation/reports/project_plan.md`
- [x] Deliverable 1 (test audit): `docs/implementation/reports/test_landscape.md`
- [x] Deliverable 2 (test architecture plan): `docs/implementation/reports/test_architecture_plan.md`
- [x] Deliverable 3 (test refactor execution): `docs/implementation/checklists/03_test_refactor.md`
- [x] Code scaffolding (package + CI + tests)
- [x] Repo cleanup: removed legacy paper-reproduction folder (`mfm/`)
- [x] MVP vertical slices:
  - [x] Local MALA (Gaussian sanity + determinism)
  - [x] MFM core loop (flow training + global flow-informed MH + ESS tempering + checkpoint/resume)
- [x] Constrained transforms: positive reals (softplus) + simplex (stick-breaking) via change-of-variables wrappers

## In Progress

- [x] Test stabilization (04): unit/integration/e2e green + stability reruns completed (see `docs/implementation/reports/test_stabilization_final_report.md`)
- [x] Architecture packet status: `downhill` (path to close current drift is clear; see coherence checklist)
- [x] Docs/release packet status: `downhill` after Diataxis baseline creation (follow-up is scoped to release automation + lint scope hardening)
- [x] Alignment follow-up Packet 1+2 status: `downhill` (packet scope closed; next backlog is policy/onboarding/observability tightening)
- [x] Improvement-direction bet status: `downhill` (top 5 directions identified and packetized in Prompt-14 artifacts)
- [x] Artifact-feature alignment status: `downhill` (alignment verdict captured; corrective/outcome packets queued)
- [x] Release-policy corrective packet status: `downhill` (C2/C3 complete; O1 baseline parity packet delivered)
- [x] Adoption packet status: `downhill` (onboarding baseline completed and documented)
- [x] Observability packet status: `downhill` (signal boundaries are now grounded; runtime sink integration remains deferred)
- [x] Parity packet status: `downhill` (baseline paper-derived diagnostics parity check is executable and documented)
- [x] Simplex packet status: `downhill` (transform + unit/integration coverage landed; contracts synced)
- [x] Test-refactor closeout packet status: `downhill` (tracking + verification are synchronized)
- [x] CLI artifact packet status: `downhill` (runtime surface implemented with schema/e2e contracts)
- [x] CLI artifact stabilization status: `downhill` (rerun proof complete; no active failure clusters)
- [x] Docs/release sync status: `downhill` (release/readiness docs aligned to current runtime and CI)

## Next

- [x] Re-ran prompt router after Prompt-11 and pre-release alignment rerun (`docs/implementation/reports/prompt_execution_plan.md`)
- [x] Execute Packet 1 from pre-release alignment gate: manifest scope alignment + lint command hardening
- [x] Re-ran router after Packet 1; prompt-03 remains recommended by phase-5 pre-release heuristic
- [x] Execute Packet 2 from pre-release alignment gate: release automation + `LICENSE` baseline
- [x] Re-ran router after Packet 2; prompt-03 + prompt-07 remain recommended by cool-down heuristics
- [x] Ran updated prompt library router; selected and executed `prompt-14-improvement-direction-bet-loop`
- [x] Executed non-repeating next gate: `prompt-15-artifact-feature-alignment-gate`
- [x] Execute next alignment packet: release distribution policy decision (GitHub-only vs package-index publish) + docs hardening
- [x] Execute next adoption packet (step 1): onboarding-focused README refresh via `prompt-05`
- [x] Execute next adoption packet (step 2): contributor onboarding baseline completion (`CONTRIBUTING.md` + runnable example script)
- [x] Execute artifact-feature alignment gate packet (`prompt-15`) before promoting CLI/artifact roadmap
- [x] Apply artifact-alignment corrective C3: enforce deferred-surface promotion gate in docs/contracts
- [x] Execute next non-repeating packet: observability contract reconciliation (`prompt-02` scoped to B3)
- [x] Apply artifact-alignment opportunity O1: paper-derived benchmark/diagnostics parity packet
- [x] Execute observability contract reconciliation packet (manifest/runbook consistency)
- [x] Execute next non-repeating packet: simplex transform support (`prompt-02` scoped to B4 implementation/tests)
- [x] Execute next non-repeating packet: test-refactor closeout (`prompt-09` scoped to Deliverable 3 tracking/verification sync)
- [x] Docs/CI guardrail enforcement script present (`scripts/ci_guardrails.py`; policy in `docs/manifest/11_ci.md`)
- [x] Constrained transform: simplex (stick-breaking) + tests
- [x] CLI + artifact schemas + e2e CLI tests
- [x] Execute next non-repeating packet: CLI/artifact runtime implementation (`prompt-02` scoped to Milestone 3)
- [x] Execute next non-repeating packet: stabilization loop for new CLI/artifact surfaces (`prompt-10`)
- [x] Execute next non-repeating packet: docs/release sync packet (`prompt-11`) for post-Milestone-3 release-readiness updates
- [x] Execute next non-repeating packet: artifact-feature alignment gate refresh (`prompt-15`) after Milestone 3 + release-doc sync
- [x] Execute next non-repeating packet: release-discipline closeout (`prompt-11`) for RC evidence packet + deferred package-index ownership metadata
- [x] Execute next non-repeating packet: threshold-policy shaping (`prompt-14`) for ESS/KSD/MMD release-gating criteria
- [x] Execute next non-repeating packet: threshold-enforcement implementation/testing (`prompt-09`) for diagnostics policy gates
- [x] Execute next non-repeating packet: post-threshold alignment closure (`prompt-03`) for metrics-risk rerun
- [x] Execute next non-repeating packet: release-governance hardening (`prompt-11`) for RC execution evidence + threshold recalibration cadence
- [x] Execute next non-repeating packet: artifact-feature alignment refresh (`prompt-15`) after release-governance hardening
- [x] Execute next non-repeating packet: stabilization confidence rerun (`prompt-10`) for diagnostics threshold repeated-run evidence
- [x] Execute next non-repeating packet: RC evidence automation implementation (`prompt-02`) to reduce manual release packet assembly
- [x] Execute next non-repeating packet: artifact payload compatibility contract expansion (`prompt-09`)
- [x] Execute next non-repeating packet: post-O2 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: repo-audit reroute refresh (`prompt-07`)
- [x] Execute next non-repeating packet: RC artifact-compatibility gate synchronization (`prompt-11`)
- [x] Execute next non-repeating packet: checkpoint compatibility/versioning direction lock (`prompt-14`)
- [x] Execute next non-repeating packet: checkpoint version-tagged payload envelope implementation (`prompt-02`)
- [x] Execute next non-repeating packet: checkpoint compatibility gate evidence integration (`prompt-11`)
- [x] Execute next non-repeating packet: post-B12/B13/B14/B15 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-checkpoint-chain artifact/routing refresh (`prompt-15`)
- [x] Execute next non-repeating packet: post-checkpoint-chain reroute refresh (`prompt-07`)
- [x] Execute next non-repeating packet: post-checkpoint-chain release-doc/readiness consistency refresh (`prompt-11`)
- [x] Execute next non-repeating packet: post-checkpoint-chain migration-direction framing (`prompt-14`)
- [x] Execute next non-repeating packet: checkpoint migration/normalization hook implementation (`prompt-02`)
- [x] Execute next non-repeating packet: migration contract-test coverage (`prompt-09`)
- [x] Execute next non-repeating packet: post-B18 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B18 artifact-feature alignment refresh (`prompt-15`)
- [x] Execute next non-repeating packet: post-B18 reroute-map refresh (`prompt-07`)
- [x] Execute next non-repeating packet: post-audit alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: deferred-distribution policy metadata consistency maintenance (`prompt-11`)
- [x] Execute next non-repeating packet: post-maintenance alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-maintenance improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: deferred-policy metadata consistency guardrail implementation (`prompt-02` scoped to `B19`)
- [x] Execute next non-repeating packet: post-B19 release-doc/readiness synchronization (`prompt-11`)
- [x] Execute next non-repeating packet: post-B19 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: B21 routing anti-loop guardrail implementation (`prompt-02`)
- [x] Execute next non-repeating packet: post-B21 reroute refresh and loop-guard verification (`prompt-07`)
- [x] Execute next non-repeating packet: post-B21 governance/docs non-repeating bridge packet (`prompt-11`)
- [x] Execute next non-repeating packet: post-B21 reroute alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B21 chain improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: deferred-policy review-date freshness guardrail implementation (`prompt-02` scoped to `B22`)
- [x] Execute next non-repeating packet: post-B22 reroute refresh and anti-loop bridge (`prompt-07`)
- [x] Execute next non-repeating packet: post-B22 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B22 chain improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: post-B23 reroute refresh and anti-loop bridge (`prompt-07`)
- [x] Execute next non-repeating packet: post-B23 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B23 chain improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: non-identity checkpoint migration closure (`prompt-02` scoped to `B24`)
- [x] Execute next non-repeating packet: post-B24 reroute refresh bridge (`prompt-07`)
- [x] Execute next non-repeating packet: post-B24 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B24 chain improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: deterministic fallback contract closure (`prompt-02` scoped to `B25`)
- [x] Execute next non-repeating packet: post-B25 reroute refresh bridge (`prompt-07`)
- [x] Execute next non-repeating packet: post-B25 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B25 chain improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: terminal-resume boundary contract implementation (`prompt-02` scoped to `B26`)
- [x] Execute next non-repeating packet: post-B26 reroute refresh bridge (`prompt-07`)
- [x] Execute next non-repeating packet: post-B26 alignment confirmation (`prompt-03`)
- [x] Execute next non-repeating packet: post-B26 chain improvement-direction reroute (`prompt-14`)
- [x] Execute next non-repeating packet: `B27` checkpoint step validation contract (`prompt-02`)
- [x] Execute next non-repeating packet: post-B27 reroute refresh bridge (`prompt-07`)
- [ ] Execute next non-repeating packet: post-B27 alignment confirmation (`prompt-03`)

## Notes

- Test suites can be selected with markers. For fast iteration, prefer `pytest -m "unit and not slow"`.

## Blocked

- None

## How To Verify (Planned)

Current:

```bash
python3 -m pip install -e ".[dev]"
python3 scripts/ci_guardrails.py --routing-only
python3 scripts/ci_guardrails.py --metadata-only
ruff check .
ruff format --check .
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q

# suite selection
pytest -m "unit and not slow"
pytest -m integration
pytest -m e2e

# CLI artifact contract
pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py

# checkpoint migration contracts
pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py
```
