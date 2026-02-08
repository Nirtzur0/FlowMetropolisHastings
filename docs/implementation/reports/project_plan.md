# Project Plan: Production-Grade Markovian Flow Matching Library

This document accumulates Deliverables 1-6 and is the primary planning artifact.

## Source Context (Current Repo State)

- Paper: `NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf`
- Extracted text used for planning: `tmp/pdfs/mfm_paper.txt`

The goal is to evolve the **algorithm and implementation** into a useful, reliable library for real inference problems.

---

## Deliverable 1: Problem & Scope Clarification

### What the app does (1-3 sentences)

Build a production-quality Python library implementing **Markovian Flow Matching (MFM)**: an adaptive MCMC sampler that learns a CNF on-the-fly via flow matching and uses it to propose global moves, optionally with adaptive tempering to discover multiple modes.

### Primary users and key workflows

- Users: ML practitioners / scientists sampling from differentiable, unnormalized targets.
- Workflows:
  - Define a target distribution (`log_prob`, optional constraints/transforms).
  - Configure and run the sampler to produce samples + diagnostics + optional checkpoints.
  - Compare against local-only baselines (MALA/HMC) via built-in diagnostics.

### Inputs

- Target: `log_prob(x)` with `x` as JAX array or PyTree (preferred).
- Config:
  - number of chains, number of steps, local/global alternation (`kQ`)
  - flow architecture and optimizer settings
  - tempering / ESS target
  - ODE solver settings
- Random seed / PRNG key.

### Outputs

- Samples (optionally transformed back to constrained space)
- Diagnostics: acceptance rates, ESS, KSD/MMD (where applicable), timing
- Learned flow parameters (optional)
- Artifacts on disk (optional): config, metrics, checkpoints

### Non-goals (MVP)

- A full probabilistic programming language (no model compiler).
- Automatic model-specific reparameterizations beyond basic transforms.
- Distributed multi-host training/sampling (single host only; multi-device later).
- A web UI or job orchestration service (deferred to Option B).

### Assumptions (explicit)

- Targets are differentiable almost everywhere and reasonably well-behaved under autodiff.
- Users can supply an unconstrained parameterization or accept library-provided transforms.
- JAX is acceptable as the primary compute backend.
- For some real problems, ODE solves will be the main cost; users will tune solver settings.

### Risks

- Numerical stability: MH acceptance must be implemented in log space; ODE integration can produce NaNs.
- Algorithmic tuning: flow training can destabilize mixing if schedules are poorly chosen.
- Reproducibility: external integrations (W&B) and heavyweight environments hurt portability.
- Dependency creep: importing many research repos makes installs brittle.

### Immediate gap analysis (vs typical paper-reproduction code)

- Paper-reproduction code is often paper-faithful but not library-grade:
  - optional integrations (e.g., W&B) can become de-facto required.
  - acceptance probability sometimes uses `exp` paths that can overflow.
  - environments can be HPC-specific; deps are not cleanly pinned for consumers.
  - nested git repos complicate provenance and packaging.

---

## Deliverable 2: Tech Stack Proposal (with rationale)

### Option A: simplest robust (recommended)

Library-first; minimal dependencies; stable contracts.

- Python 3.11+
- JAX for autodiff + vectorization + accelerators
- Flax + Optax for vector field nets + training
- Diffrax for ODE solving (with fallback)
- Pydantic v2 for config schemas, artifact schemas, and boundary validation
- Typer for CLI
- Ruff + Pyright + Pytest + GitHub Actions

### Option B: more scalable/advanced

Add a service for managing long-running jobs:

- FastAPI for job submission/status
- Postgres for run metadata
- Redis + RQ/Arq for background workers
- Object storage for artifacts
- OTel + Prometheus metrics

### Decision

Choose **Option A** for MVP. Defer Option B until the library is stable and widely usable.

Docs updated by this deliverable:

- `docs/manifest/02_tech_stack.md`
- `docs/manifest/03_decisions.md`

---

## Deliverable 3: Architecture (Source of Truth)

### High-level diagram description (modules/services + data flows)

Single-process library:

- `Sampler` orchestrates:
  - local kernel `Q` steps (MALA/HMC),
  - global kernel `P` steps (flow-informed MH in reference space),
  - CNF training via flow matching on the current ensemble,
  - optional tempering schedule updates (`beta`).

Data flows:

1. User target -> `Target` wrapper (optional transforms)
2. `Sampler` -> produces chain states
3. Chain states -> FM loss -> flow parameter update
4. Flow parameters -> global kernel proposals
5. Samples + metrics -> diagnostics + artifacts (optional)

### Contracts for key boundaries

- Target boundary: `Target` protocol (see `docs/manifest/04_api_contracts.md`)
- Sampler boundary: `Sampler.run(...) -> RunOutput` with typed outputs
- Artifact boundary: schema-validated JSON/NPZ outputs (see `docs/manifest/05_data_model.md`)

### Error handling policy and reliability strategy

- Default fail-fast on NaN/inf in:
  - log_prob evaluations
  - ODE solver outputs
  - divergence estimates / logdet
- Optional recovery:
  - reduce local step size on repeated divergence
  - reduce ODE tolerances or step counts
  - temporarily freeze flow updates if loss explodes
- Checkpoint/resume for long jobs.

### Security model (auth, secrets, threat model basics)

Library-first threat model: avoid logging secrets; optional integrations must be opt-in.

### Performance model (likely bottlenecks)

- ODE integration per proposal (forward + inverse) is expensive.
- Divergence/logdet estimation:
  - exact Jacobian trace is O(d^2) and infeasible for large d.
  - default should be Hutchinson trace estimator (HTE).
- JIT compilation overhead: structure code to JIT per-step functions without entangling logging.

Docs updated by this deliverable:

- `docs/manifest/01_architecture.md`
- `docs/manifest/04_api_contracts.md`
- `docs/manifest/05_data_model.md`

---

## Deliverable 4: Project Structure & Conventions

### Repository structure (target state)

```text
flowmh/                 # production package (name TBD)
tests/                  # pytest
examples/               # runnable scripts (non-test)
docs/                   # documentation system
```

### Code style tools

- Lint/format: Ruff
- Typecheck: Pyright
- Tests: Pytest

### Config strategy (12-factor)

- Environment variables only for:
  - artifact dirs
  - optional integrations
  - performance toggles
- Run config is a validated Pydantic model, serializable to JSON for reproducibility.

### Secrets management

- Library: env vars only (no secret store). Never log env vars by default.

### Logging conventions

- JSON logs with stable keys: `run_id`, `step`, `beta`, `loss`, accept rates, timing.

### Versioning strategy

- SemVer
- Public API stability policy:
  - 0.x: may change with deprecations
  - 1.0: stable sampler + target contract

Docs updated by this deliverable:

- `docs/manifest/12_conventions.md`
- `docs/manifest/09_runbook.md`
- `docs/manifest/11_ci.md`
- `docs/manifest/08_deployment.md`

---

## Deliverable 5: Feature Breakdown -> Milestones -> Tasks

### Epics

- Epic A: Core library contracts (Target, configs, transforms)
- Epic B: Local kernels (MALA, step-size adaptation, invariants)
- Epic C: CNF flow model + FM loss + ODE abstraction
- Epic D: Global kernels (flow-informed IMH/RWMH/CIS) + tempering (ESS schedule)
- Epic E: Diagnostics + artifacts + checkpoint/resume
- Epic F: CLI + examples
- Epic G: CI + release packaging

### Milestones

See `docs/implementation/checklists/02_milestones.md` for executable checklists.

---

## Deliverable 6: Testing Strategy (First-Class)

### Unit tests

- MH acceptance in log space:
  - accepts/rejects match reference implementation
  - stable under large log-prob differences (no overflow)
- Tempering:
  - `beta` monotonicity
  - ESS target met within tolerance
- Transforms:
  - round-trip (constrain/unconstrain)
  - Jacobian corrections sanity checks

### Integration tests

- End-to-end sampler on:
  - standard Gaussian (moment checks)
  - 2D 4-mode mixture (mode coverage)
- Checkpoint/resume determinism
- “Flow frozen” production phase invariants

### Contract tests

- Config schema validation and serialization
- Artifact schema validation (`config.json`, `metrics.jsonl`)

### Smoke/performance tests

- Time-bounded run on a toy target to detect accidental O(d^2) regressions.

Docs updated by this deliverable:

- `docs/manifest/10_testing.md`
