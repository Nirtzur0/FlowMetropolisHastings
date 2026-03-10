# Product Requirements Document (PRD)

## Problem statement

Current MCMC workflows for difficult, unnormalized targets often force a tradeoff: local samplers (for example MALA) are stable but can mix slowly across modes, while global learned proposals can be brittle or hard to operationalize. FlowMH addresses this by providing a testable library that combines local and flow-informed global MH transitions with optional ESS-driven tempering in one reproducible JAX-first API.

## Users and jobs-to-be-done

- Applied scientist:
  - Job: sample from a differentiable unnormalized target and recover stable statistics with minimal infrastructure.
- ML/research engineer:
  - Job: run and modify MFM components (flow training, tempering, global kernels) while keeping tests and CI behavior reliable.
- Library contributor:
  - Job: add features/fixes without breaking public APIs, reproducibility, or docs/quality guardrails.

## In-scope workflows

- WF-01: Local baseline sampling with `run_mala` for vector-valued targets.
- WF-02: MFM core loop with configurable local/global step schedule and optional ESS tempering via `run_mfm`.
- WF-03: Checkpoint/resume for long MFM runs using configured checkpoint directories.
- WF-04: Development workflow to validate changes through CI-equivalent lint/type/test commands.
- WF-05: Toy-target based verification flows for regression/integration confidence.

## Out-of-scope / non-goals

- Building a probabilistic programming language or model compiler.
- Building a managed runtime platform (hosted service, dashboard, or orchestration backend).
- Shipping distributed multi-host execution in the current iteration.
- Guaranteeing support for non-differentiable targets or arbitrary constrained transforms in MVP scope.

## Success metrics

- SM-01: CI workflow remains green on `ruff check .`, `ruff format --check .`, `pyright`, `pytest`.
- SM-02: Integration tests for MALA and MFM Gaussian paths pass.
- SM-03: MFM checkpoint/resume integration test passes and remains deterministic under fixed seeds/config.
- SM-04: Core objective, PRD, and checklist artifacts are present and internally consistent.

## Requirements (functional + non-functional)

### Functional requirements

- FR-01: Provide stable top-level entrypoints for `run_mala`, `run_mfm`, and their config/result objects.
- FR-02: `run_mala` must execute batched local MALA transitions and return samples + aggregate acceptance rate.
- FR-03: `run_mfm` must run the loop of local/global moves, optional tempering, and flow training.
- FR-04: `run_mfm` must support checkpoint persistence and resume from a prior checkpoint path.
- FR-05: Provide target utilities and transform wrappers to support common toy and constrained-target workflows.

### Non-functional requirements

- NFR-01: Reproducibility via explicit PRNG-key-driven randomness.
- NFR-02: Numerical robustness in acceptance and sampler stability-critical paths.
- NFR-03: Testability through unit/integration/e2e suites with marker-driven execution.
- NFR-04: Operability on Python 3.11+ with documented run commands and docs traceability.

## Risks and assumptions

### Risks

- R-01: Numerical instability (NaN/inf, unstable acceptance probabilities) under aggressive settings.
- R-02: Flow training instability can degrade mixing or produce low-quality global proposals.
- R-03: Scope creep in docs/code changes can break reproducibility and maintainability.
- R-04: Pickle checkpointing introduces security risk if loaded from untrusted sources.

### Assumptions

- A-01: Users provide differentiable log-probability functions suitable for JAX autodiff.
- A-02: JAX/Flax/Optax stack remains the accepted base for this library.
- A-03: Integration tests on toy targets are sufficient as release-gate indicators for MVP correctness.
- A-04: Single-host workflows are adequate for current user needs.

## Acceptance criteria mapping

| AC ID | Requirement(s) | Pass/fail behavior | Verification approach | Files |
| --- | --- | --- | --- | --- |
| AC-01 | FR-01, NFR-04 | `docs/manifest/00_overview.md` contains complete `## Core Objective` block with required sections. | Manual docs review. | `docs/manifest/00_overview.md` |
| AC-02 | NFR-04 | PRD exists with all required sections and explicit risks/assumptions/TODOs. | Manual docs review. | `docs/implementation/reports/prd.md` |
| AC-03 | FR-01, FR-02 | Public API supports MALA execution path without API break. | `pytest -m integration -q tests/integration/sampler/test_run_mala_gaussian.py` | `flowmh/__init__.py`, `flowmh/sampler/mala_sampler.py` |
| AC-04 | FR-01, FR-03 | Public API supports MFM execution path without API break. | `pytest -m integration -q tests/integration/sampler/test_run_mfm_gaussian.py` | `flowmh/__init__.py`, `flowmh/sampler/mfm_sampler.py` |
| AC-05 | FR-04, NFR-01 | Resume from checkpoint reproduces deterministic continuation semantics for fixed seeds/config. | `pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py` | `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py` |
| AC-06 | FR-05 | Current constrained transform baseline remains correct for softplus/transformed-target behavior. | `pytest -m unit -q tests/unit/transforms/test_softplus_transform.py tests/unit/transforms/test_transformed_target.py` | `flowmh/transforms/softplus.py`, `flowmh/targets/transformed.py` |
| AC-07 | NFR-02, NFR-03 | Tempering behavior remains stable on targeted unit checks. | `pytest -m unit -q tests/unit/tempering/test_ess.py` | `flowmh/tempering/ess.py`, `flowmh/config.py` |
| AC-08 | NFR-03, NFR-04 | CI-equivalent local quality gate passes. | `ruff check . && ruff format --check . && pyright && pytest` | `.github/workflows/ci.yml`, `pyproject.toml` |

## Open questions / TODOs

- TODO-01: Decide whether to formalize PyTree support as a first-class public contract in `docs/manifest/04_api_contracts.md`.
- TODO-02: Decide whether checkpoint serialization should migrate from pickle to a safer schema-based format for wider distribution.
- TODO-03: Define acceptance thresholds for sampling quality metrics (ESS/KSD/MMD) that are release-gating rather than informational.
- TODO-04: Confirm near-term roadmap ordering for simplex transforms and CLI entrypoints referenced in older planning docs.
- TODO-05: Clarify whether future architecture work will keep docs-only boundaries or include code milestones in the next packet.
