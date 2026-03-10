# Deployment

Current deployment surface is a Python package/library distribution.

## Current Scope

- Primary interfaces:
  - Python API (`run_mala`, `run_mfm`)
  - CLI command (`flowmh run --config ...`)
- Runtime model: local process execution (developer/research machine)
- CI validation: GitHub Actions workflow (`.github/workflows/ci.yml`)

## Build / Release Shape

- Build artifacts: wheel + sdist (packaging model)
- Versioning: SemVer policy (`docs/reference/versioning_policy.md`)
- Release artifact trail: changelog + release-readiness checklist

## Automation Status

- Implemented:
  - CI quality gates (`ruff`, `pyright`, `pytest`) and docs guardrails.
  - Tag-triggered release workflow with build artifact upload, RC evidence artifact capture, and GitHub Release creation (`.github/workflows/release.yml`).
- Not yet implemented:
  - package-index publish automation (for example PyPI), intentionally deferred by current distribution policy.

## Distribution Policy Boundary

- Current policy: GitHub Releases are the canonical distribution channel for current scope (`v0.x`).
- Promotion gate for package-index publishing:
  - complete artifact-feature alignment corrective packet (`docs/implementation/checklists/08_artifact_feature_alignment.md`), and
  - approve a release expansion milestone in `docs/implementation/checklists/02_milestones.md`.

## Environments

- Local CPU JAX environment (supported by default dependencies)
- Accelerator-specific setups are environment-dependent and not standardized in this repo yet.

## Explicit Non-Current Surface

- Service deployment topology (API/DB/worker) is not implemented.
