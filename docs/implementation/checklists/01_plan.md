# Checklist: Plan (Prompt-01 PRD -> Acceptance Criteria)

## Current Packet (2026-03-22 Branding)

- [x] AC-L01: FlowMH has a deterministic, repo-local vector logo source.
  - AC: `docs/assets/branding/flowmh-logo.svg` exists, is SVG-only, and remains legible on light backgrounds.
  - Verify: `python3 - <<'PY'
import xml.etree.ElementTree as ET
ET.parse("docs/assets/branding/flowmh-logo.svg")
print("svg-ok")
PY`
  - Files: `docs/assets/branding/flowmh-logo.svg`
  - Docs: `docs/manifest/03_decisions.md`, `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: OpenAI Image API generation; rejected for this packet because `OPENAI_API_KEY` is not set and a repo-local SVG is deterministic/editable.

- [x] AC-L02: The repo front door exposes the new logo without changing technical claims.
  - AC: `README.md` embeds the logo near the title and keeps the evidence-aware messaging intact.
  - Verify: Manual review of `README.md`; `qlmanage -t -s 1024 -o tmp/logo-preview docs/assets/branding/flowmh-logo.svg >/dev/null`
  - Files: `README.md`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: N/A

## Now (shape packet)

- [x] AC-01: Core objective is fully specified and canonical in `docs/manifest/00_overview.md`.
  - AC: `## Core Objective` includes objective statement, non-goals, success metrics, constraints, do-not-break invariants, and 3-8 primary user journeys.
  - Verify: Manual review of `docs/manifest/00_overview.md` headings/content.
  - Files: `docs/manifest/00_overview.md`
  - Docs: `docs/implementation/reports/prd.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

- [x] AC-02: PRD exists with measurable scope and required sections.
  - AC: `docs/implementation/reports/prd.md` contains all required headings and explicit risks, assumptions, and TODO/open-question tracking.
  - Verify: Manual review of `docs/implementation/reports/prd.md`.
  - Files: `docs/implementation/reports/prd.md`
  - Docs: `docs/manifest/00_overview.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

## Next (execution packets)

- [ ] AC-03: MALA API path stays stable and runnable.
  - AC: `run_mala` continues to run end-to-end on the Gaussian integration path with no API breakage.
  - Verify: `pytest -m integration -q tests/integration/sampler/test_run_mala_gaussian.py`
  - Files: `flowmh/__init__.py`, `flowmh/sampler/mala_sampler.py`
  - Docs: `docs/manifest/04_api_contracts.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

- [ ] AC-04: MFM API path stays stable and runnable.
  - AC: `run_mfm` continues to run end-to-end on the Gaussian integration path with no API breakage.
  - Verify: `pytest -m integration -q tests/integration/sampler/test_run_mfm_gaussian.py`
  - Files: `flowmh/__init__.py`, `flowmh/sampler/mfm_sampler.py`
  - Docs: `docs/manifest/04_api_contracts.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

- [ ] AC-05: Checkpoint/resume remains deterministic and correct.
  - AC: MFM resume behavior matches expected continuation semantics under fixed seeds/config.
  - Verify: `pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py`
  - Files: `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py`
  - Docs: `docs/manifest/10_testing.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

- [ ] AC-06: Constrained transform baseline remains correct.
  - AC: Softplus transform and transformed-target correction paths pass unit contract tests.
  - Verify: `pytest -m unit -q tests/unit/transforms/test_softplus_transform.py tests/unit/transforms/test_transformed_target.py`
  - Files: `flowmh/transforms/softplus.py`, `flowmh/targets/transformed.py`
  - Docs: `docs/manifest/04_api_contracts.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

- [ ] AC-07: Tempering behavior remains stable on unit contracts.
  - AC: ESS tempering monotonicity/stability checks pass.
  - Verify: `pytest -m unit -q tests/unit/tempering/test_ess.py`
  - Files: `flowmh/tempering/ess.py`, `flowmh/config.py`
  - Docs: `docs/manifest/01_architecture.md`, `docs/manifest/10_testing.md`
  - Alternatives: N/A

- [ ] AC-08: CI-equivalent quality gate remains green.
  - AC: Local run of canonical quality commands succeeds with no new failures.
  - Verify: `ruff check . && ruff format --check . && pyright && pytest`
  - Files: `.github/workflows/ci.yml`, `pyproject.toml`
  - Docs: `docs/manifest/11_ci.md`, `docs/implementation/00_status.md`
  - Alternatives: N/A

## Not now

- [x] Define release-gating numeric thresholds for ESS/KSD/MMD quality metrics.
  - AC: Threshold policy exists with rationale and is linked from testing docs.
  - Verify: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band`; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py`; manual review of `docs/manifest/10_testing.md`.
  - Files: `docs/manifest/10_testing.md`, `tests/unit/tempering/test_ess.py`, `tests/integration/diagnostics/test_paper_parity_metrics.py`
  - Docs: `docs/implementation/reports/improvement_directions.md`, `docs/implementation/checklists/06_release_readiness.md`
  - Alternatives: N/A
