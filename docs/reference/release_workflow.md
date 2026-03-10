# Release Workflow Reference

This page maps local release actions to current CI automation.

## Distribution policy (decision)

- Current policy (2026-02-08): **GitHub Releases only** for current scope (`v0.x` line).
- Package-index publication (for example PyPI) is intentionally deferred until a dedicated distribution packet is approved.
- Revisit trigger:
  - first external package-index consumer requirement.
  - explicit policy update in this document.
- Deferred package-index governance metadata:
  - Owner: release maintainer rotation (`maintainer` role).
  - Trigger: first approved package-index consumer requirement or explicit policy update in `docs/reference/release_workflow.md`.
  - Next review date: 2026-03-15.
  - Last synchronized: 2026-02-09 (`prompt-02` post-B21 `B22` metadata-freshness guardrail packet).
  - Tracking checklist: `docs/implementation/checklists/06_release_readiness.md`.

## Current CI reality

Current workflow present:
- `.github/workflows/ci.yml`
- `.github/workflows/release.yml` (tag-triggered release pipeline)

Release workflow evidence outputs:
- `rc-evidence-${run_id}` artifact uploaded by `.github/workflows/release.yml` (always, including failed runs).
- Includes `rc_evidence_summary.md` plus gate logs (`lint`, `format`, `typecheck`, `tests`, `threshold_gates`, `artifact_compatibility`, `checkpoint_compatibility`, `build`, `environment`).
- Canonical release-gate step -> evidence-log mapping:
  - `threshold_gates` -> `threshold_unit_ess.txt`, `threshold_integration_diagnostics.txt`
  - `artifact_compatibility` -> `compatibility_unit_artifacts.txt`, `compatibility_e2e_artifacts.txt`
  - `checkpoint_compatibility` -> `checkpoint_boundary_contract.txt`, `checkpoint_unsupported_version.txt`, `checkpoint_migration_contracts.txt`

## Local release actions (maintainer)

1. Update docs and changelog.
2. Run quality gates locally.
3. Push branch and ensure CI passes.
4. Create release tag and GitHub Release.

Recommended local command set:

```bash
python3 -m pip install -e ".[dev]"
python3 scripts/ci_guardrails.py --routing-only
python3 scripts/ci_guardrails.py --metadata-only
ruff check .
ruff format --check .
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Optional metadata-freshness simulation (local only):

```bash
python3 scripts/ci_guardrails.py --metadata-only --today 2026-03-16
```

Release-candidate diagnostics threshold gate:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

Release-candidate artifact compatibility gate:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/artifacts/test_schemas.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable
```

Release-candidate checkpoint compatibility gate:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__unsupported_schema_version__raises
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__v1_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__legacy_migrator_override__controls_normalized_payload tests/integration/data_contracts/test_persistence_contracts.py::test_resume_from_checkpoint__invalid_migrator_output__raises
```

Threshold recalibration governance (ESS/KSD/MMD):

- Review cadence:
  - at every RC/stable release attempt.
  - at least once per quarter while thresholds remain active.
- Mandatory recalibration triggers:
  - dependency/runtime changes in `jax`, `jaxlib`, `numpy`, or `scipy`.
  - semantic changes to tempering defaults or ESS targeting behavior.
  - semantic changes to diagnostics implementations or their calibration fixtures.
  - sampler changes that materially alter proposal/acceptance dynamics.
- Recalibration procedure:
  - rerun the threshold-gate commands above on deterministic paths.
  - if threshold values change, update `docs/manifest/10_testing.md` and `docs/implementation/checklists/06_release_readiness.md` in the same packet.
  - reroute for objective confirmation (`prompt-03`) after threshold updates.

Ruff scope note:
- `project-prompts` is excluded in `pyproject.toml` so these commands stay focused on repository-owned code.

## CI mapping table

| Release activity | Current mapping | Status |
| --- | --- | --- |
| Lint/type/test gating | `.github/workflows/ci.yml` | Implemented |
| Docs/routing guardrails on PR | `scripts/ci_guardrails.py` steps in CI (`--routing-only`, `--metadata-only`, changed-path PR diff checks) | Implemented |
| Tag-triggered release checks | `.github/workflows/release.yml` | Implemented |
| Artifact build + upload | `.github/workflows/release.yml` (`python -m build`, artifact upload) | Implemented |
| Automated GitHub release notes | `.github/workflows/release.yml` (`softprops/action-gh-release`) | Implemented |
| RC evidence artifact capture | `.github/workflows/release.yml` (`rc-evidence-${run_id}`) | Implemented |
| Artifact compatibility gates in release evidence | `.github/workflows/release.yml` (`tests/unit/artifacts` + targeted e2e compatibility check) | Implemented |
| Checkpoint compatibility gates in release evidence | `.github/workflows/release.yml` (`checkpoint boundary contract` + `unsupported-version rejection` + migration hook contract checks) | Implemented |
| Artifact publish to package index (for example PyPI) | No workflow step yet (policy-deferred) | Deferred |

## Release-doc synchronization note (post Milestone 3)

- CLI/artifact runtime surfaces are now implemented and documented:
  - `flowmh run --config ...`
  - `config.json`, `metrics.jsonl`, `samples.npz`
- Release candidates should keep `docs/reference/cli.md`, `docs/reference/data_formats.md`, and `CHANGELOG.md` aligned with shipped behavior.

## Release-candidate dry-run packet (2026-02-08)

- Planned RC tag: `v0.2.0-rc1`.
- Planned stable target: `v0.2.0`.
- Version policy rationale: CLI/artifact feature delivery after `0.1.0` is a backward-compatible feature addition, so next stable target is a minor bump.
- Evidence artifacts:
  - `CHANGELOG.md` (`Unreleased` RC-planning entry)
  - `docs/how_to/upgrade_notes_rc_2026-02-08.md`
  - `docs/implementation/checklists/06_release_readiness.md`

## Release-candidate executed gate packet (2026-02-09)

- Candidate commit: `e0bfd66`
- Planned RC tag unchanged: `v0.2.0-rc1` (no tag created by this packet).
- Executed local gate summary:
  - `ruff check .` -> pass
  - `ruff format --check .` -> pass
  - `pyright` -> pass
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q` -> pass (single JAX deprecation warning)
  - threshold gates (`ESS`/`MMD`/`KSD`) -> pass
  - artifact compatibility gates (`config/metrics additive fields`, `samples.npz` additive keys, schema-version gate) -> pass
  - checkpoint compatibility gates (`v1` envelope boundary contract + unsupported-version rejection + migration hook contracts) -> pass
- Evidence artifacts:
  - `docs/implementation/checklists/06_release_readiness.md`
  - `docs/implementation/03_worklog.md`

CI evidence-automation note:
- Subsequent release workflow runs produce `rc-evidence-${run_id}` artifacts that can be used as canonical RC evidence references instead of manual-only command transcription.

Post-checkpoint-chain consistency note (2026-02-09):
- Release workflow command maps and evidence log names are synchronized across:
  - `docs/reference/release_workflow.md`
  - `docs/implementation/checklists/06_release_readiness.md`
  - `docs/manifest/11_ci.md`

Post-audit deferred-policy consistency note (2026-02-09):
- Deferred package-index policy metadata (owner/trigger/review date) is synchronized across:
  - `docs/reference/release_workflow.md`
  - `docs/implementation/checklists/06_release_readiness.md`
  - `docs/manifest/11_ci.md`

Post-B19 release-doc synchronization note (2026-02-09):
- Deferred-policy metadata guardrail command paths and canonical metadata fields are synchronized across:
  - `docs/reference/release_workflow.md`
  - `docs/implementation/checklists/06_release_readiness.md`
  - `docs/manifest/11_ci.md`

Post-B21 routing-guardrail note (2026-02-09):
- Prompt-routing anti-loop command path is synchronized across:
  - `scripts/ci_guardrails.py` (`--routing-only`, default `--prompt-window 3`)
  - `.github/workflows/ci.yml`
  - `docs/manifest/11_ci.md`

Post-B21 governance/docs bridge synchronization note (2026-02-09):
- Release-governance references remain synchronized after the non-repeating bridge packet across:
  - `docs/reference/release_workflow.md`
  - `docs/implementation/checklists/06_release_readiness.md`
  - `docs/manifest/11_ci.md`

Post-B22 metadata-freshness guardrail note (2026-02-09):
- Deferred-policy guardrail now enforces review-date freshness in addition to field consistency:
  - `scripts/ci_guardrails.py` (`--metadata-only`, optional `--today YYYY-MM-DD`)
  - `.github/workflows/ci.yml`
  - `docs/manifest/11_ci.md`

## Deferred release-expansion items

- Package-index publish automation and credential policy (activate only when policy changes from GitHub-only).
- Provenance/signing policy if distribution scope broadens beyond current line.

Track readiness in `docs/implementation/checklists/06_release_readiness.md`.
