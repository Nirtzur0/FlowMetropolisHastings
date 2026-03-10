# Upgrade Notes: v0.2.0-rc1 (Draft)

This document is the release-candidate dry-run artifact for Prompt-11 closeout work. No tag is created by this packet.

## Upgrade Summary

- From version: `0.1.0`
- To version: `0.2.0-rc1` (planned)
- Planned stable target: `0.2.0`
- Release date: 2026-02-08 (dry-run packet)
- Risk level: medium

## Breaking Changes

- [x] None
- [ ] Yes (list each with migration path)

## Behavior Changes

- Sampling behavior changes:
  - no algorithmic contract break from `0.1.0`; behavior remains library-first MALA/MFM.
- Configuration default changes:
  - none in this packet.
- Output format changes:
  - none relative to current Milestone 3 docs/contracts.
- CLI/artifact contract changes (`config.json`, `metrics.jsonl`, `samples.npz`):
  - contracts are now first-class release-tracked surfaces and must remain schema-compatible.

## Migration Steps

1. Update dependency/version to the release candidate when tagged.
2. Update configs only if release notes call out optional new fields.
3. Re-run validation commands:

```bash
ruff check .
ruff format --check .
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

4. Compare expected outputs using integration/e2e tests.
5. Run CLI artifact contract checks:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py
```

## Rollback Notes

- Previous known-good version: `0.1.0`
- Rollback command/process: checkout previous release tag and reinstall package.
- Data compatibility notes: CLI artifacts remain backward-compatible at current schema versions.

## Verification Checklist

- [x] Changelog entry added (`CHANGELOG.md`).
- [x] Versioning policy checked (`docs/reference/versioning_policy.md`).
- [x] Release checklist updated (`docs/implementation/checklists/06_release_readiness.md`).
- [x] Deferred package-index governance metadata reviewed (`docs/reference/release_workflow.md`).
