# Changelog

All notable changes to this project are documented in this file.

The format is inspired by Keep a Changelog and this project follows SemVer (see `docs/reference/versioning_policy.md`).

## [Unreleased]

### Release Candidate Planning

- Planned next release candidate tag: `v0.2.0-rc1` (minor bump from `0.1.0`, stable target `v0.2.0`).
- Upgrade-notes dry-run artifact: `docs/how_to/upgrade_notes_rc_2026-02-08.md`.
- Package-index publishing remains policy-deferred; governance metadata is tracked in `docs/reference/release_workflow.md` and `docs/implementation/checklists/06_release_readiness.md`.
- Executed RC-quality gate evidence packet captured on `2026-02-09` for candidate commit `e0bfd66` (lint/format/type/tests + diagnostics threshold gates).

### Added

- Prompt-system docs baseline and routing outputs for PRD, audit, alignment, and architecture coherence packets.
- Diataxis-oriented documentation set under `docs/`.
- First-class CLI entrypoint: `flowmh run --config ...` (`flowmh/cli.py`, console script in `pyproject.toml`).
- Artifact export subsystem with schema-validated outputs:
  - `config.json` (`RunArtifactConfig`)
  - `metrics.jsonl` (`MetricRecord`)
  - `samples.npz` (validated keys/shapes)
- CLI/artifact contract tests:
  - `tests/e2e/data_contracts/test_cli_artifact_outputs.py`
  - `tests/unit/artifacts/test_schemas.py`

### Changed

- Architecture, API-contract, and data-model manifest docs were refreshed to match current repository reality.
- Release/readiness and reference docs were synchronized to reflect Milestone 3 CLI/artifact implementation and stabilization evidence.
- Release workflow now captures and uploads RC evidence artifacts (`rc-evidence-${run_id}`) with gate logs and summary metadata.
- `.gitignore` artifact rule was narrowed from `artifacts/` to `/artifacts/` so source paths like `flowmh/artifacts/` remain tracked.

### Fixed

- Prompt-router false test-failure signal caused by `flake` wording in status prose was removed from status text.

### Security

- Checkpoint trust boundary (pickle files must be treated as trusted/local only) is documented consistently across README and docs.

## [0.1.0] - 2026-02-06

### Added

- Initial FlowMH library MVP (`run_mala`, `run_mfm`, configs, kernels, flow training, tempering, checkpoint/resume).
- CI quality gates (`ruff`, `pyright`, `pytest`) and guardrail workflow integration.
- Unit/integration/e2e pytest structure with marker-based selection.

[Unreleased]: https://github.com/Nirtzur0/flow-metropolis-hastings/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Nirtzur0/flow-metropolis-hastings/releases/tag/v0.1.0
