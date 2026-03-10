# How-To: Upgrade Notes Template

Use this template for each release that changes behavior, interfaces, or defaults.
Recommended path: `docs/how_to/upgrade_notes_<YYYY-MM-DD>_<tag>.md`.

## Upgrade Summary

- From version:
- To version:
- Release date:
- Risk level: low / medium / high

## Breaking Changes

- [ ] None
- [ ] Yes (list each with migration path)

## Behavior Changes

- Sampling behavior changes:
- Configuration default changes:
- Output format changes:
- CLI/artifact contract changes (`config.json`, `metrics.jsonl`, `samples.npz`):

## Migration Steps

1. Update dependency/version.
2. Update configs (if required).
3. Re-run validation commands:

```bash
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

4. Compare expected outputs using existing integration/e2e tests.

5. Run CLI artifact contract checks:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py
```

## Rollback Notes

- Previous known-good version:
- Rollback command/process:
- Data compatibility notes:

## Verification Checklist

- [ ] Changelog entry added (`CHANGELOG.md`).
- [ ] Versioning policy checked (`docs/reference/versioning_policy.md`).
- [ ] Release checklist updated (`docs/implementation/checklists/06_release_readiness.md`).
- [ ] Deferred package-index governance metadata reviewed (`docs/reference/release_workflow.md`).
