# Checklist: Milestones (Deliverable 5)

## Milestone 0: Scaffolding + CI

- [x] Create Python package skeleton + tooling (`ruff`, `pyright`, `pytest`, `pre-commit`).
  - AC: `ruff`, `pyright`, `pytest` run locally; CI mirrors local commands.
  - Verify: `python3 -m pip install -e ".[dev]"`, `ruff check .`, `ruff format --check .`, `pyright`, `pytest -q`
  - Files: `pyproject.toml`, `README.md`, `.gitignore`, `flowmh/__init__.py`, `flowmh/config.py`, `.github/workflows/ci.yml`, `tests/test_mala_gaussian.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: black+isort+flake8 vs ruff; mypy vs pyright

## Milestone 1: MVP Sampler (Toy Targets)

- [x] Implement `Target` contract and minimal MALA local kernel.
  - AC: Samples from standard normal match mean/var within tolerance.
  - Verify: `pytest -q`
  - Files: `flowmh/targets/protocols.py`, `flowmh/kernels/mala.py`, `flowmh/sampler/mala_sampler.py`, `tests/test_mala_gaussian.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: BlackJAX direct dependency vs internal minimal kernel (built minimal internal kernel)

- [x] Implement flow model + FM loss + global kernel (RWMH/IMH in reference space).
  - AC: `run_mfm(...)` runs end-to-end and produces finite samples/losses; global step is log-space MH; supports `rwmh` and `imh`.
  - Verify: `pytest -q` (see `tests/test_mfm_gaussian.py`)
  - Files: `flowmh/flow/cnf.py`, `flowmh/flow/training.py`, `flowmh/flow/vector_field_net.py`, `flowmh/kernels/global_flow.py`, `flowmh/sampler/mfm_sampler.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: Diffrax vs odeint (chose `odeint` for MVP; Diffrax remains an option)

- [x] Implement ESS-based tempering (beta schedule).
  - AC: `beta` monotonically increases to 1 when possible; bisection targets `ess_frac` within tolerance.
  - Verify: `pytest -q` (see `tests/test_tempering_ess.py`)
  - Files: `flowmh/tempering/ess.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: fixed ladder vs ESS-based (implemented ESS-based)

## Milestone 2: Hardening

- [x] Checkpoint/resume with deterministic equivalence tests.
  - AC: resume reproduces the same samples/metrics given fixed seeds.
  - Verify: `pytest -q` (see `tests/test_mfm_checkpoint_resume.py`)
  - Files: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: NPZ/msgpack/orbax (used pickle for MVP with explicit safety note)

- [x] Constrained transform: positive reals (Softplus) + change-of-variables wrapper.
  - AC: softplus round-trip works; change-of-variables log-prob matches manual derivation.
  - Verify: `pytest -q` (see `tests/test_transforms_softplus.py`)
  - Files: `flowmh/transforms/softplus.py`, `flowmh/targets/transformed.py`, `tests/test_transforms_softplus.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: distrax bijectors vs custom minimal (implemented minimal)

- [x] Constrained transform: simplex (stick-breaking) + tests.
  - AC: stick-breaking round-trip works; Jacobian is correct; toy simplex target runs.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/transforms/test_stick_breaking_transform.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/transforms/test_simplex_target_mala.py`.
  - Files: `flowmh/transforms/stick_breaking.py`, `flowmh/transforms/__init__.py`, `tests/unit/transforms/test_stick_breaking_transform.py`, `tests/integration/transforms/test_simplex_target_mala.py`
  - Docs: `docs/manifest/04_api_contracts.md`, `docs/manifest/10_testing.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: distrax bijectors vs custom minimal

## Milestone 3: Usability

- [x] CLI with artifact writing and schema-validated outputs.
  - AC: `flowmh run --config ...` writes `config.json`, `metrics.jsonl`, `samples.npz`.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py`.
  - Files: `flowmh/cli.py`, `flowmh/artifacts/*`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`
  - Docs: `docs/reference/cli.md`, `docs/reference/data_formats.md`, `docs/manifest/09_runbook.md`, `docs/manifest/05_data_model.md`
  - Alternatives: Typer vs Click vs argparse (implemented with `argparse` for minimal dependency overhead)

## Architecture Coherence Follow-up (from Prompt-04)

- [x] Align manifest scope claims with current runtime reality (or implement missing scope explicitly).
  - AC: `docs/manifest/02_tech_stack.md`, `docs/manifest/05_data_model.md`, `docs/manifest/08_deployment.md`, and `docs/manifest/09_runbook.md` no longer imply implemented CLI/artifact surfaces unless code + tests exist.
  - Verify: manual docs/code diff against `flowmh/` paths; `pyright`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q`.
  - Files: `docs/manifest/02_tech_stack.md`, `docs/manifest/05_data_model.md`, `docs/manifest/08_deployment.md`, `docs/manifest/09_runbook.md` (and optionally `flowmh/cli.py`, `flowmh/artifacts/*` if implemented).
  - Docs: `docs/implementation/checklists/00_architecture_coherence.md`, `docs/implementation/reports/architecture_coherence_report.md`.
  - Alternatives: docs-first correction now vs implementation-first packet.

- [x] Harden lint command scope for submodule-safe quality gates.
  - AC: local/CI lint commands are deterministic with `project-prompts/` present.
  - Verify: `ruff check .`, `ruff format --check .` (or updated canonical command), plus CI-equivalent run.
  - Files: `pyproject.toml`, `.github/workflows/ci.yml`.
  - Docs: `docs/manifest/11_ci.md`, `docs/manifest/09_runbook.md`, `docs/implementation/00_status.md`.
  - Alternatives: explicit exclude in Ruff config vs narrowed command targets in CI/runbook.

## Alignment + Improvement Follow-up (Prompt-03 + Prompt-14)

- [x] Decide and document release distribution policy (GitHub-only vs package-index publish) and implement corresponding automation boundary.
  - AC: release target is explicit in docs and workflow behavior is unambiguous.
  - Verify: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`, `.github/workflows/release.yml`.
  - Files: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`, `.github/workflows/release.yml`.
  - Docs: `docs/implementation/checklists/06_release_readiness.md`, `docs/implementation/checklists/07_alignment_review.md`.
  - Prompt chain: `prompt-11 -> prompt-02 -> prompt-03`
  - Alternatives: keep GitHub Release only with explicit defer criteria vs implement package-index publish now.

- [x] Complete contributor onboarding baseline (`CONTRIBUTING.md` + runnable example script).
  - AC: a new contributor can follow one canonical path for install, quality gates, tests, and troubleshooting.
  - Verify: onboarding dry-run from `CONTRIBUTING.md` and linked paths in `README.md`/`docs/INDEX.md`, plus `python3 scripts/run_mfm_mixture_example.py`.
  - Files: `CONTRIBUTING.md`, `README.md`, `docs/INDEX.md`, `scripts/` example path.
  - Docs: `docs/troubleshooting.md`, `docs/manifest/09_runbook.md`.
  - Prompt chain: `prompt-05 -> prompt-02 -> prompt-03`
  - Alternatives: minimal onboarding doc now vs full contributor playbook later.

- [x] Reconcile observability contract with implemented runtime signals and explicit deferred items.
  - AC: each observability signal has concrete source-path evidence or a deferred milestone tag.
  - Verify: docs/code consistency review across observability + runbook + interpretation guides; `pytest -m e2e -q tests/e2e/data_contracts/test_end_to_end_output_sanity.py`; `pytest -m unit -q tests/unit/tempering/test_ess.py`; `pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py`; `pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py`.
  - Files: `docs/manifest/07_observability.md`, `docs/manifest/09_runbook.md`, `docs/how_to/interpret_outputs.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `docs/implementation/checklists/08_artifact_feature_alignment.md`.
  - Prompt chain: `prompt-02 -> prompt-10 -> prompt-03`
  - Alternatives: implement instrumentation now vs tighten docs scope first.

- [x] Complete simplex constrained-transform support with correctness tests.
  - AC: simplex transform round-trip and Jacobian behavior are covered by unit/integration tests and pass in CI.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/transforms/test_stick_breaking_transform.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/transforms/test_simplex_target_mala.py`.
  - Files: `flowmh/transforms/*`, `flowmh/targets/*`, `tests/unit/*`, `tests/integration/*`.
  - Docs: `docs/manifest/04_api_contracts.md`, `docs/manifest/10_testing.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-09`
  - Alternatives: defer transform breadth and keep API scope at positive-reals only.

- [x] Run artifact-feature alignment gate before promoting deferred CLI/artifact roadmap to implementation.
  - AC: artifact-feature alignment verdict and top corrections/opportunities are captured and routed into milestones.
  - Verify: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Files: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/implementation/checklists/02_milestones.md`.
  - Docs: `docs/manifest/05_data_model.md`, `docs/manifest/08_deployment.md`, `docs/reference/data_formats.md`.
  - Prompt chain: `prompt-15 -> prompt-02 -> prompt-03`
  - Alternatives: implement CLI/artifact features directly without an evidence-fit gate.

- [x] Apply artifact-alignment corrective outcome C2: finalize release distribution policy boundary.
  - AC: distribution target is explicit (GitHub-only or GitHub+package-index) and workflow/docs are consistent.
  - Verify: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`, `.github/workflows/release.yml`, `docs/implementation/checklists/06_release_readiness.md`.
  - Files: `docs/reference/release_workflow.md`, `docs/manifest/08_deployment.md`, `.github/workflows/release.yml`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Prompt chain: `prompt-11 -> prompt-02 -> prompt-03`
  - Alternatives: defer package-index path and keep explicit GitHub-only scope.

- [x] Apply artifact-alignment corrective outcome C3: enforce artifact-gated promotion rule for deferred CLI/artifact surfaces.
  - AC: deferred-surface promotion criteria are explicit and reference artifact-fit gates.
  - Verify: milestone/docs review across `02_milestones`, `05_data_model`, and `reference/data_formats`.
  - Files: `docs/implementation/checklists/02_milestones.md`, `docs/manifest/05_data_model.md`, `docs/reference/data_formats.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Prompt chain: `prompt-15 -> prompt-02 -> prompt-03`
  - Alternatives: promote CLI/artifact implementation without artifact gate.

- [x] Execute artifact-alignment opportunity O1: add a paper-derived benchmark/diagnostics parity packet.
  - AC: at least one artifact-backed parity check is implemented and documented.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py`; docs interpretation/update review.
  - Files: `tests/integration/diagnostics/test_paper_parity_metrics.py`, `docs/how_to/interpret_outputs.md`, `docs/manifest/07_observability.md`, `docs/manifest/09_runbook.md`, `docs/implementation/checklists/02_milestones.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`, `docs/manifest/10_testing.md`.
  - Prompt chain: `prompt-02 -> prompt-09 -> prompt-03`
  - Alternatives: keep current toy-only verification scope.

- [x] Execute artifact-alignment opportunity O2: implement artifact export MVP path with schema/e2e contracts.
  - AC: canonical CLI command writes schema-validated `config.json`, `metrics.jsonl`, and `samples.npz`.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py`.
  - Files: `flowmh/cli.py`, `flowmh/artifacts/*`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`.
  - Docs: `docs/reference/cli.md`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/implementation/checklists/08_artifact_feature_alignment.md`.
  - Prompt chain: `prompt-02 -> prompt-09 -> prompt-11 -> prompt-03`
  - Alternatives: defer runtime artifact surfaces and keep docs-only contracts.

- [ ] Keep package-index publish expansion as a policy-triggered optional packet (artifact-alignment O3).
  - AC: if distribution policy expands beyond GitHub-only, trusted-publishing automation is documented and executable for tagged releases.
  - Verify: docs/workflow review across release workflow, deployment policy, and release-readiness checklist.
  - Files: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Prompt chain: `prompt-00 -> prompt-11 -> prompt-02 -> prompt-03`
  - Owner: release maintainer rotation (`maintainer` role).
  - Trigger: first approved package-index consumer requirement or explicit policy update in `docs/reference/release_workflow.md`.
  - Review date: 2026-03-15.
  - Alternatives: keep GitHub-only distribution for current scope.

## Quality Policy Follow-up (Prompt-14 Rerun)

- [x] Define release-gating numeric threshold policy for ESS/KSD/MMD.
  - AC: thresholds are explicit (metric, bound type, bound value, rationale) and linked from testing + release-readiness docs.
  - Verify: manual docs consistency review across testing policy, plan checklist, and release-readiness checklist.
  - Files: `docs/manifest/10_testing.md`, `docs/implementation/checklists/01_plan.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`.
  - Prompt chain: `prompt-14 -> prompt-09 -> prompt-03`
  - Alternatives: keep qualitative-only diagnostics parity checks.

- [x] Add deterministic diagnostics baseline calibration packet.
  - AC: threshold values are justified by reproducible baseline evidence with stable seed/config methodology.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py` plus baseline-specific diagnostics checks (to be added).
  - Files: `tests/integration/diagnostics/`, `tests/helpers/`, `docs/manifest/10_testing.md`.
  - Docs: `docs/how_to/interpret_outputs.md`, `docs/manifest/09_runbook.md`.
  - Prompt chain: `prompt-09 -> prompt-02 -> prompt-03`
  - Alternatives: set threshold values without calibration evidence.

- [x] Enforce threshold checks in CI/release readiness flow.
  - AC: release verification requires threshold-bound diagnostics checks in addition to qualitative parity ordering checks.
  - Verify: `.github/workflows/ci.yml`, `docs/implementation/checklists/06_release_readiness.md`, and diagnostics tests all reference the same threshold verification path.
  - Files: `tests/integration/diagnostics/`, `.github/workflows/ci.yml`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/reference/release_workflow.md`, `docs/manifest/10_testing.md`.
  - Prompt chain: `prompt-09 -> prompt-11 -> prompt-03`
  - Alternatives: keep thresholds as docs-only policy with no automated gate.

- [x] Re-run alignment gate after threshold packet and close residual metrics-risk item.
  - AC: alignment report/checklist update records post-threshold evidence and re-scores objective metrics risk.
  - Verify: manual evidence review in `docs/implementation/checklists/07_alignment_review.md` and `docs/implementation/reports/alignment_review.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`.
  - Prompt chain: `prompt-03`
  - Alternatives: defer rerun and keep prior residual metrics-risk status.

## Alignment Closure Follow-up (Prompt-03 Post-Threshold)

- [x] Execute one concrete release-candidate readiness evidence pass.
  - AC: release-readiness checklist includes date-stamped executed command block and pass/fail summary on candidate commit.
  - Verify: `docs/implementation/checklists/06_release_readiness.md`, `docs/reference/release_workflow.md`.
  - Files: `docs/implementation/checklists/06_release_readiness.md`, `CHANGELOG.md`, `docs/how_to/upgrade_notes_rc_2026-02-08.md`.
  - Docs: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`.
  - Prompt chain: `prompt-11 -> prompt-03`
  - Alternatives: keep dry-run-only release evidence.

- [x] Add threshold recalibration trigger/cadence to release/testing governance.
  - AC: policy defines when ESS/KSD/MMD thresholds must be reviewed (for example dependency/runtime shifts) and where evidence is recorded.
  - Verify: `docs/manifest/10_testing.md`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Files: `docs/manifest/10_testing.md`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`.
  - Prompt chain: `prompt-11 -> prompt-03`
  - Alternatives: keep fixed thresholds with no formal recalibration cadence.

## Artifact-Alignment Refresh (Prompt-15 Post-Governance)

- [x] Refresh artifact-feature alignment gate after RC evidence + recalibration governance packet.
  - AC: artifact alignment verdict and matrix reflect post-governance release/testing evidence.
  - Verify: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Files: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-15`
  - Alternatives: keep prior pre-governance alignment snapshot.

- [x] Expand diagnostics parity/stability confidence envelope for release candidates (O1 follow-up).
  - AC: repeated deterministic runs for threshold-gate diagnostics are recorded in stabilization artifacts.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py` (repeated runs) and stabilization checklist/report updates.
  - Files: `tests/integration/diagnostics/`, `docs/implementation/checklists/04_test_stabilization.md`, `docs/implementation/reports/test_stabilization_final_report.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Prompt chain: `prompt-10 -> prompt-09 -> prompt-03`
  - Alternatives: keep single-pass diagnostics confidence only.

- [x] Automate RC evidence capture from CI/release workflow outputs (O4 follow-up).
  - AC: RC checklist references one canonical CI artifact/output path instead of manual-only command transcription.
  - Verify: review `.github/workflows/release.yml` outputs and matching references in release workflow/readiness docs.
  - Files: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Prompt chain: `prompt-02 -> prompt-11 -> prompt-03`
  - Alternatives: keep RC evidence packets manually assembled.

- [x] Expand artifact payload compatibility contracts beyond MVP schema checks (O2 follow-up).
  - AC: compatibility expectations for artifact schema evolution are encoded in tests and reflected in data-format docs.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/artifacts/test_schemas.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable`.
  - Files: `tests/unit/artifacts/`, `tests/e2e/data_contracts/`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Prompt chain: `prompt-09 -> prompt-02 -> prompt-03`
  - Alternatives: keep contract scope at current MVP-only schema assertions.

## Checkpoint Compatibility Follow-up (Prompt-14 Post-O2/O4)

- [x] Define and implement version-tagged checkpoint payload envelope (B12/B13).
  - AC: checkpoint persistence includes explicit schema version metadata and documented compatibility policy; unsupported versions fail with actionable errors.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py`.
  - Files: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/improvement_directions.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-09 -> prompt-03`
  - Alternatives: continue best-effort checkpoint compatibility with no explicit version envelope.

- [x] Add release evidence/checklist checkpoint-compatibility gate after B12/B13 implementation (B15).
  - AC: RC evidence packet includes checkpoint compatibility verification step + evidence log references.
  - Verify: review `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, and `docs/implementation/checklists/06_release_readiness.md`.
  - Files: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/improvement_directions.md`.
  - Prompt chain: `prompt-11 -> prompt-03`
  - Alternatives: keep checkpoint compatibility checks as local/manual-only verification.

## Checkpoint Migration Follow-up (Prompt-14 Post-`v1` Closure)

- [x] Define checkpoint migration compatibility matrix/policy for versions beyond `v1` (B16).
  - AC: docs define supported migration directions, rejection semantics, and operator guidance for non-`v1` checkpoints.
  - Verify: review `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, and `docs/manifest/09_runbook.md` for synchronized migration language.
  - Files: `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`, `docs/manifest/09_runbook.md`.
  - Docs: `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/improvement_directions.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Alternatives: keep migration behavior implicit and rely only on hard rejection.
  - Status: completed in Prompt-02 packet (policy synchronized in data formats/data model/runbook).

- [x] Implement migration/normalization hook in checkpoint load path while preserving `v1` + legacy behavior (B17).
  - AC: checkpoint load path uses an explicit migration-aware normalization helper with deterministic behavior for supported versions.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py`.
  - Files: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/`.
  - Docs: `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Prompt chain: `prompt-02 -> prompt-09 -> prompt-03`
  - Alternatives: postpone implementation until a concrete `v2` payload exists.
  - Status: completed in Prompt-02 packet via `normalize_mfm_checkpoint_payload(...)` + migration registry integration.

- [x] Add migration contract tests and synchronize any new migration checks into release evidence mapping (B18).
  - AC: migration expectations are encoded in integration/data-contract tests and reflected in release-readiness evidence docs/workflow when applicable.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises`; review `.github/workflows/release.yml` and `docs/implementation/checklists/06_release_readiness.md`.
  - Files: `tests/integration/data_contracts/test_persistence_contracts.py`, `.github/workflows/release.yml`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/improvement_directions.md`.
  - Prompt chain: `prompt-09 -> prompt-11 -> prompt-03`
  - Alternatives: keep migration assurances as docs-only guidance.
  - Status: completed in Prompt-09 packet via migration dispatch contract tests and `checkpoint_migration_contracts.txt` release evidence mapping.

## Artifact-Alignment Refresh (Prompt-15 Post-B18)

- [x] Refresh artifact-feature alignment matrix after B18 closure (C7).
  - AC: artifact matrix/checklist reflects migration contract closure and current residual deferred scope.
  - Verify: review `docs/implementation/checklists/08_artifact_feature_alignment.md` and `docs/implementation/reports/artifact_feature_alignment.md`.
  - Files: `docs/implementation/checklists/08_artifact_feature_alignment.md`, `docs/implementation/reports/artifact_feature_alignment.md`.
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-15`
  - Alternatives: keep pre-B18 artifact alignment snapshot.
  - Status: completed in Prompt-15 post-B18 refresh packet.

- [x] Refresh repo-audit reroute map after post-B18 artifact alignment closure (O5).
  - AC: reroute map reflects current closed/open outcomes with explicit loop guards and a non-repeating next packet.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/07_alignment_review.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Alternatives: keep stale reroute mapping from pre-B18 closure context.
  - Status: completed in Prompt-07 post-B18 reroute refresh packet.

## Audit-Reroute Follow-up (Prompt-07 Post-B18)

- [x] Run post-audit alignment confirmation gate after reroute-map refresh.
  - AC: explicit alignment verdict and corrective mapping are refreshed with post-audit evidence.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md` and `docs/implementation/reports/alignment_review.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`.
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-03`
  - Alternatives: skip alignment rerun after reroute-map refresh.
  - Status: completed in Prompt-03 post-audit alignment packet.

- [x] Run targeted release-doc/readiness consistency maintenance for deferred distribution policy metadata (`O3/B10`).
  - AC: package-index deferred-policy metadata and release-gate mapping remain synchronized across workflow, runbook, and release-readiness docs.
  - Verify: review `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, and `docs/manifest/11_ci.md`.
  - Files: `.github/workflows/release.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`.
  - Docs: `docs/implementation/checklists/07_alignment_review.md`.
  - Prompt chain: `prompt-11 -> prompt-03`
  - Alternatives: defer maintenance until policy trigger only.
  - Status: completed in Prompt-11 deferred-policy consistency maintenance packet.

- [x] Run post-maintenance alignment confirmation gate.
  - AC: alignment verdict remains current after deferred-policy metadata maintenance and non-repeating next packet is selected.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-03`
  - Alternatives: skip alignment confirmation and rely on stale post-audit verdict.
  - Status: completed in Prompt-03 post-maintenance alignment packet.

- [x] Run improvement-direction reroute packet after post-maintenance alignment closure.
  - AC: improvement backlog is re-scored and one non-repeating, bounded next bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-14 -> prompt-03`
  - Alternatives: keep routing in maintenance-only loops without a fresh strategic reroute.
  - Status: completed in Prompt-14 post-maintenance reroute packet.

- [x] Implement deferred-policy metadata consistency guardrail automation (`B19`).
  - AC: CI/docs guardrail fails when deferred package-index metadata (`owner`, `trigger`, `review date`) drifts across canonical release-governance docs.
  - Verify: run guardrail command path used by CI and validate fail/pass behavior with intentionally diverged/synchronized metadata.
  - Files: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/manifest/11_ci.md`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`.
  - Prompt chain: `prompt-02 -> prompt-11 -> prompt-03`
  - Alternatives: continue manual periodic metadata consistency maintenance packets.
  - Status: completed in Prompt-02 packet via guardrail parser/check implementation + CI metadata-only step.

- [x] Run post-B19 release-doc/readiness synchronization packet.
  - AC: release workflow/readiness/CI docs explicitly reference the new metadata guardrail command path and remain internally consistent.
  - Verify: review `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, and `docs/manifest/11_ci.md`.
  - Files: `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`.
  - Docs: `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-11 -> prompt-03`
  - Alternatives: rely on implementation packet docs updates without a bounded release-doc sync pass.
  - Status: completed in Prompt-11 post-B19 release-doc/readiness synchronization packet.

- [x] Run post-B19 alignment confirmation gate.
  - AC: alignment verdict remains current after B19 implementation + release-doc synchronization and next non-repeating packet is selected.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`.
  - Prompt chain: `prompt-03`
  - Alternatives: keep prior alignment verdict without a post-B19 rerun.
  - Status: completed in Prompt-03 post-B19 alignment packet.

- [x] Add prompt-routing non-repeating window guardrail (`B21`).
  - AC: routing process flags immediate prompt repeats inside a configured recent-packet window before recommendations are finalized.
  - Verify: run deterministic guardrail check against prompt plan history and ensure repeated IDs are reported.
  - Files: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/implementation/reports/prompt_execution_plan.md`, `checkbox.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`.
  - Prompt chain: `prompt-02 -> prompt-07 -> prompt-03`
  - Alternatives: continue manual reroute-loop checks in docs-only packets.
  - Status: completed in Prompt-02 packet via routing packet parser/check + CI `--routing-only` step.

- [x] Run post-B21 reroute refresh packet (`O5` follow-up).
  - AC: repo audit checklist reflects routing anti-loop automation and recommends a non-repeating next packet.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B21 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-11 -> prompt-03`
  - Alternatives: rely on stale pre-B21 reroute mapping.
  - Status: completed in Prompt-07 packet; Packet 46 rerouted to `prompt-11` to satisfy anti-loop window before `prompt-03`.

- [x] Run post-B21 governance/docs non-repeating bridge packet.
  - AC: release-governance docs and guardrail references are refreshed in a bounded packet that keeps anti-loop constraints satisfied.
  - Verify: review `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-11 -> prompt-03`
  - Alternatives: rerun `prompt-03` immediately and violate anti-loop window guardrail.
  - Status: completed in Prompt-11 bridge packet; Packet 47 rerouted to `prompt-03`.

- [x] Run post-B21 reroute alignment confirmation gate.
  - AC: alignment verdict is refreshed after B21 + reroute-refresh updates and next non-repeating packet remains explicit.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-03`
  - Alternatives: rely on pre-reroute alignment verdict.
  - Status: completed in Prompt-03 packet; Packet 48 rerouted to `prompt-14`.

- [x] Run post-B21 chain improvement-direction reroute packet.
  - AC: improvement-direction backlog is refreshed after post-B21 alignment closure and one bounded non-repeating next implementation bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Alternatives: continue maintenance/audit loops without selecting a bounded next implementation bet.
  - Status: completed in Prompt-14 packet; Packet 49 rerouted to `prompt-02` for `B22`.

- [x] Implement deferred-policy review-date freshness guardrail (`B22`).
  - AC: deferred-policy review-date metadata is freshness-checked automatically and stale dates fail with actionable guidance.
  - Verify: run metadata guardrail command path against stale and synchronized review-date values, then confirm docs stay consistent.
  - Files: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/reference/release_workflow.md`, `docs/implementation/checklists/06_release_readiness.md`, `docs/manifest/11_ci.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-03`
  - Alternatives: keep review-date cadence as manual calendar discipline only.
  - Status: completed in Prompt-02 packet; Packet 50 rerouted to `prompt-07` as anti-loop bridge before `prompt-03`.

- [x] Run post-B22 reroute refresh packet (`O5` follow-up).
  - AC: reroute map reflects B22 implementation deltas and keeps the next packet non-repeating under anti-loop guardrails.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B22 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Alternatives: rerun `prompt-03` immediately and violate anti-loop window checks.
  - Status: completed in Prompt-07 packet; Packet 51 rerouted to `prompt-03`.

- [x] Run post-B22 alignment confirmation gate.
  - AC: alignment verdict is refreshed after B22 guardrail implementation and reroute bridge completion, and next non-repeating packet remains explicit.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-03`
  - Status: completed in Prompt-03 packet; Packet 52 rerouted to `prompt-14`.
  - Alternatives: keep pre-B22 alignment verdict without bounded rerun.

- [x] Run post-B22 chain improvement-direction reroute packet.
  - AC: improvement-direction backlog is refreshed after post-B22 alignment closure and one bounded non-repeating next implementation bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-14 packet; Packet 53 rerouted to `prompt-02` for `B23`.
  - Alternatives: continue maintenance/audit loops without selecting a bounded next implementation bet.

- [x] Implement checkpoint migrator registration API hardening (`B23`).
  - AC: checkpoint migration extensibility supports explicit migrator registration with deterministic validation and duplicate-protection.
  - Verify: run migration contract tests covering registration success/failure paths and confirm docs describe the supported extension API.
  - Files: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/checkpointing/__init__.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 54 rerouted to `prompt-07` as anti-loop bridge before `prompt-03`.
  - Alternatives: keep direct global-dict mutation as the primary migration extensibility path.

- [x] Run post-B23 reroute refresh packet (`O5` follow-up).
  - AC: reroute map captures B23 implementation closure and recommends a non-repeating immediate next packet under active anti-loop guardrails.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B23 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Status: completed in Prompt-07 packet; Packet 55 rerouted to `prompt-03`.
  - Alternatives: run `prompt-03` immediately and violate anti-loop routing checks.

- [x] Run post-B23 alignment confirmation gate.
  - AC: alignment verdict is refreshed after B23 implementation + post-B23 reroute bridge and the next non-repeating packet remains explicit.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-03 -> prompt-14`
  - Status: completed in Prompt-03 packet; Packet 56 rerouted to `prompt-14`.
  - Alternatives: continue strategy/implementation packets without a post-B23 alignment rerun.

- [x] Run post-B23 chain improvement-direction reroute packet.
  - AC: improvement-direction backlog is refreshed after post-B23 alignment closure and one bounded non-repeating next implementation bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-14 packet; Packet 57 rerouted to `prompt-02` for `B24`.
  - Alternatives: continue maintenance/implementation packets without selecting a bounded post-B23 next bet.

- [x] Implement concrete non-identity checkpoint migration closure (`B24`).
  - AC: resume behavior is explicit for legacy payloads missing `flow_fourier_random`, with contract-tested migration behavior and preserved unsupported-version safeguards.
  - Verify: run checkpoint migration contract tests for missing-`flow_fourier_random` legacy payload behavior plus existing unsupported-schema/invalid-migrator checks.
  - Files: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 58 rerouted to `prompt-07` as anti-loop bridge before post-B24 alignment confirmation.
  - Alternatives: keep non-identity migration support deferred and require manual payload surgery for legacy missing-field checkpoints.

- [x] Run post-B24 reroute refresh bridge (`O5` follow-up).
  - AC: reroute map captures B24 implementation closure and recommends a non-repeating immediate next packet under active anti-loop guardrails.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B24 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Status: completed in Prompt-07 packet; Packet 59 rerouted to `prompt-03` for post-B24 alignment confirmation.
  - Alternatives: run `prompt-03` immediately and fail anti-loop routing checks.

- [x] Run post-B24 alignment confirmation gate.
  - AC: alignment verdict is refreshed after B24 migration closure and next non-repeating packet remains explicit.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-03`
  - Status: completed in Prompt-03 packet; Packet 60 rerouted to `prompt-14` for post-B24 chain improvement-direction reroute.
  - Alternatives: continue implementation packets without confirming post-B24 alignment.

- [x] Run post-B24 chain improvement-direction reroute packet.
  - AC: improvement-direction backlog is refreshed after post-B24 alignment closure and one bounded non-repeating next implementation bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-03`
  - Status: completed in Prompt-14 packet; Packet 61 rerouted to `prompt-02` for `B25`.
  - Alternatives: continue maintenance/implementation packets without selecting a bounded post-B24 next bet.

- [x] Implement deterministic fallback contract for migrated checkpoints missing `flow_fourier_random` (`B25`).
  - AC: repeated resumes from the same migrated payload lacking `flow_fourier_random` are deterministic and this behavior is explicitly documented.
  - Verify: run checkpoint migration/resume integration contracts covering repeated-resume determinism for missing-`flow_fourier_random` payloads plus existing unsupported-schema/non-migrated missing-field failures.
  - Files: `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 62 rerouted to `prompt-07` as anti-loop bridge before post-B25 alignment confirmation.
  - Alternatives: keep deterministic fallback expectations implicit and unverified for migrated missing-field checkpoints.

- [x] Run post-B25 reroute refresh bridge (`O5` follow-up).
  - AC: reroute map captures B25 implementation closure and recommends a non-repeating immediate next packet under active anti-loop guardrails.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B25 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Status: completed in Prompt-07 packet; Packet 63 rerouted to `prompt-03` for post-B25 alignment confirmation.
  - Alternatives: run `prompt-03` immediately and fail anti-loop routing checks.

- [x] Run post-B25 alignment confirmation gate.
  - AC: alignment verdict is refreshed after B25 deterministic fallback closure and next non-repeating packet remains explicit.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-03`
  - Status: completed in Prompt-03 packet; Packet 64 rerouted to `prompt-14` for post-B25 chain improvement-direction reroute.
  - Alternatives: continue implementation packets without confirming post-B25 alignment.

- [x] Run post-B25 chain improvement-direction reroute packet.
  - AC: improvement-direction backlog is refreshed after post-B25 alignment closure and one bounded non-repeating next implementation bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-14 packet; Packet 65 rerouted to `prompt-02` for `B26`.
  - Alternatives: continue maintenance/implementation packets without selecting a bounded post-B25 next bet.

- [x] Implement terminal-resume boundary contract for `run_mfm` (`B26`).
  - AC: resume paths where checkpoint step is at or beyond configured `n_steps` have explicit deterministic behavior and avoid stack-time failures.
  - Verify: run integration resume contracts covering terminal/out-of-range resume boundaries and existing migration compatibility checks.
  - Files: `flowmh/sampler/mfm_sampler.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 66 rerouted to `prompt-07` as anti-loop bridge before post-B26 alignment confirmation.
  - Alternatives: keep terminal-resume semantics implicit and tolerate generic stack-time runtime errors.

- [x] Run post-B26 reroute refresh bridge (`O5` follow-up).
  - AC: reroute map captures B26 implementation closure and recommends a non-repeating immediate next packet under active anti-loop guardrails.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B26 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Status: completed in Prompt-07 packet; Packet 67 rerouted to `prompt-03` for post-B26 alignment confirmation.
  - Alternatives: run `prompt-03` immediately and fail anti-loop routing checks.

- [x] Run post-B26 alignment confirmation gate.
  - AC: alignment verdict is refreshed after B26 closure and next non-repeating packet remains explicit.
  - Verify: review `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/checklists/07_alignment_review.md`, `docs/implementation/reports/alignment_review.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-03`
  - Status: completed in Prompt-03 packet; Packet 68 rerouted to `prompt-14` for post-B26 chain improvement-direction reroute.
  - Alternatives: continue implementation packets without confirming post-B26 alignment.

- [x] Run post-B26 chain improvement-direction reroute packet.
  - AC: improvement-direction backlog is refreshed after post-B26 alignment closure and one bounded non-repeating next implementation bet is selected.
  - Verify: review `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, and `docs/implementation/reports/prompt_execution_plan.md`.
  - Files: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/checklists/02_milestones.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`, `checkbox.md`.
  - Prompt chain: `prompt-14 -> prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-14 packet; Packet 69 rerouted to `prompt-02` for `B27` checkpoint step validation.
  - Alternatives: continue maintenance/implementation packets without selecting a bounded post-B26 next bet.

- [x] Implement checkpoint step validation contract for `run_mfm` (`B27`).
  - AC: invalid checkpoint step payloads (non-int, negative, non-scalar) fail fast with explicit errors; valid integer steps resume as before.
  - Verify: run integration persistence contracts for invalid step payloads plus existing resume boundary contracts.
  - Files: `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md`.
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/03_improvement_bets.md`, `docs/implementation/reports/prompt_execution_plan.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-02 -> prompt-07 -> prompt-03`
  - Status: completed in Prompt-02 packet; Packet 70 rerouted to `prompt-07` as anti-loop bridge before post-B27 alignment confirmation.
  - Alternatives: keep implicit `int(...)` coercion and accept ambiguous resume errors on malformed payloads.

- [x] Run post-B27 reroute refresh bridge (`O5` follow-up).
  - AC: reroute map captures B27 implementation closure and recommends a non-repeating immediate next packet under active anti-loop guardrails.
  - Verify: review `checkbox.md` and `docs/implementation/reports/prompt_execution_plan.md` for post-B27 reroute evidence.
  - Files: `checkbox.md`, `docs/implementation/reports/prompt_execution_plan.md`.
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`.
  - Prompt chain: `prompt-07 -> prompt-03`
  - Status: completed in Prompt-07 packet; Packet 71 rerouted to `prompt-03` for post-B27 alignment confirmation.
  - Alternatives: run `prompt-03` immediately and fail anti-loop routing checks.
