# Versioning Policy

## Versioning scheme

FlowMH follows Semantic Versioning (SemVer): `MAJOR.MINOR.PATCH`.

- `MAJOR`: incompatible public API changes.
- `MINOR`: backward-compatible feature additions.
- `PATCH`: backward-compatible bug fixes.

## Compatibility rules

Public compatibility scope includes:
- top-level exports in `flowmh/__init__.py`
- documented config/result contracts in `docs/manifest/04_api_contracts.md`
- CLI artifact contracts in `docs/reference/cli.md` and `docs/reference/data_formats.md` (including `RunArtifactConfig.schema_version`)

Behavior may change across minor versions for non-public/internal modules unless promoted to public contract.

## Deprecation policy

- Add deprecation note in `CHANGELOG.md` before removal.
- Keep deprecated surfaces for at least one minor release unless critical security/correctness issues require immediate removal.
- Provide migration notes for removed or renamed APIs.

## Migration policy

For any breaking change:
- document migration steps in release notes,
- update `docs/how_to/upgrade_notes_template.md` for affected users,
- add/update tests that lock new behavior.

## Pre-release expectations

Before tagging a release:
- quality gate commands are green,
- release checklist is completed (`docs/implementation/checklists/06_release_readiness.md`),
- changelog and upgrade notes are updated.
