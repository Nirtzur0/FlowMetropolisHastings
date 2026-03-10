# Architecture

This document is the canonical architecture source for the current FlowMH repository state.

## Scope, Constraints, and Quality Scenarios

### Scope

FlowMH is a library-first Python package that implements Markovian Flow Matching (MFM) sampling with:
- local MALA updates,
- flow-informed global MH updates,
- optional ESS tempering,
- checkpoint/resume,
- test-oriented diagnostics helpers,
- a CLI run path that exports reproducibility artifacts.

### Constraints

- Runtime scope is local Python/JAX execution (no service deployment surface in current implementation).
- Determinism relies on explicit PRNG key threading through sampling code.
- Checkpoints are pickle-based and must be treated as trusted-local only.
- CI quality gates are defined in `.github/workflows/ci.yml`.

### Quality Scenarios

1. Deterministic reproducibility: repeated runs with identical seeds/config produce identical outputs.
   - Evidence: `tests/integration/sampler/test_run_mala_gaussian.py`, `tests/integration/sampler/test_run_mfm_gaussian.py`.
2. Numerical stability in acceptance logic: MH accept/reject logic is evaluated in log space.
   - Evidence: `flowmh/kernels/mala.py`, `flowmh/kernels/global_flow.py`.
3. Resume reliability: checkpoint/resume continues from persisted step with equivalent tail behavior.
   - Evidence: `tests/integration/sampler/test_mfm_checkpoint_resume.py`.
4. Boundary validation: invalid shapes/config values fail fast with explicit errors.
   - Evidence: `flowmh/sampler/mala_sampler.py`, `flowmh/sampler/mfm_sampler.py`, `flowmh/targets/toy.py`.
5. Maintainer confidence: marker-structured tests and CI gates catch regressions.
   - Evidence: `pyproject.toml`, `.github/workflows/ci.yml`, `tests/`.

## System Diagram (Current)

```text
[User Python Code]
    |
    v
[flowmh public API: run_mala / run_mfm]
    |
    +--> [CLI: flowmh run --config] --> [artifact writers] --> [local filesystem]
    |
    +--> [sampler orchestrator] --> [kernels (mala/global_flow)]
    |                               [tempering]
    |                               [flow training + CNF]
    |
    +--> [targets + transforms]
    |
    +--> [checkpointing (pickle)] --> [local filesystem]
    |
    +--> [diagnostics helpers]

Cross-cutting: tests + CI + docs guardrails
```

## C4-1 System Context

### System

- System of interest: `flowmh` library package.

### External actors and systems

- Applied scientist / ML researcher using Python APIs.
- Contributor running local dev/test commands and CI.
- Local filesystem for checkpoints.
- GitHub Actions runner for CI verification.

### Boundaries

- In scope: library APIs, algorithm modules, tests, docs.
- Out of scope for current implementation: hosted API/service runtime, web UI, distributed job orchestration.

## C4-2 Containers

| Container | Responsibility | Key Paths | Status |
| --- | --- | --- | --- |
| Public API container | Stable entrypoints and exported contracts | `flowmh/__init__.py`, `flowmh/sampler/__init__.py` | Implemented |
| Sampling orchestrator container | Execute step loop, schedule local/global moves, handle checkpoint hooks | `flowmh/sampler/mala_sampler.py`, `flowmh/sampler/mfm_sampler.py` | Implemented |
| Kernels + flow math container | MALA/global kernels, CNF integration, flow training, tempering | `flowmh/kernels/`, `flowmh/flow/`, `flowmh/tempering/` | Implemented |
| Target + transform container | Target protocols, annealed and transformed target boundaries | `flowmh/targets/`, `flowmh/transforms/` | Implemented |
| Persistence container | Save/load checkpoint payloads | `flowmh/checkpointing/pickle_ckpt.py` | Implemented (pickle-only) |
| CLI + artifact container | Parse run config and write `config.json`, `metrics.jsonl`, `samples.npz` | `flowmh/cli.py`, `flowmh/artifacts/` | Implemented |
| Diagnostics container | KSD/MMD helper computations | `flowmh/diagnostics/` | Implemented (limited integration) |
| Delivery/verification container | CI, lint/type/test guardrails, docs execution tracking | `.github/workflows/ci.yml`, `scripts/ci_guardrails.py`, `docs/implementation/` | Implemented |

## C4-3 Components

Detailed only for the highest-risk container: MFM orchestrator.

| Component | Responsibility | Key Paths | Notes |
| --- | --- | --- | --- |
| `init_mfm` | Validate config, initialize or resume run state | `flowmh/sampler/mfm_sampler.py` | Resume path reconstructs flow/train state from checkpoint payload |
| `mfm_one_step` | One loop iteration: tempering update, local/global step, flow training | `flowmh/sampler/mfm_sampler.py` | Chooses global vs local by `kq` schedule |
| `mala_step` | Local MH transition | `flowmh/kernels/mala.py` | Supports PyTree positions via flatten/unflatten |
| `global_flow_step` | Flow-informed global MH transition (`rwmh`/`imh`) | `flowmh/kernels/global_flow.py` | Uses forward/inverse CNF + log-space acceptance |
| `train_flow_one_step` | Update flow parameters from flow-matching objective | `flowmh/flow/training.py` | Optax AdamW + gradient clipping |
| `next_beta_from_ess` | ESS-based tempering schedule update | `flowmh/tempering/ess.py` | Bisection to target ESS fraction |
| `save_mfm_checkpoint` | Persist deterministic continuation state | `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py` | Pickle trust boundary |

## Runtime Scenarios

### Scenario 1: Local-only MALA run (happy path)

1. User builds `RunConfig` and `log_prob` function.
2. `run_mala` validates init shape and chain count.
3. Loop executes `mala_step` with log-space MH acceptance.
4. `MALAResult(samples, acceptance_rate)` returned.

Evidence: `flowmh/sampler/mala_sampler.py`, `flowmh/kernels/mala.py`.

### Scenario 2: MFM run with tempering + periodic global moves (happy path)

1. User builds `MFMConfig` and target log density.
2. `init_mfm` creates base/annealed targets and flow train state.
3. Each step updates `beta` (if enabled), runs local or global kernel, trains flow.
4. `MFMResult` tensors are collected and returned.

Evidence: `flowmh/sampler/mfm_sampler.py`, `flowmh/kernels/global_flow.py`, `flowmh/flow/training.py`, `flowmh/tempering/ess.py`.

### Scenario 3: Resume from checkpoint (happy path)

1. Existing checkpoint `mfm_step_*.pkl` is loaded.
2. Resume state is reconstructed (`key`, `beta`, chain state, flow params/optimizer state).
3. Run continues from `step+1` and yields tail-equivalent outputs.

Evidence: `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`.

### Scenario 4: CLI run with artifact export (happy path)

1. User runs `flowmh run --config <config.json>`.
2. CLI validates config schema and resolves target + MFM config.
3. CLI executes `run_mfm` and writes `config.json`, `metrics.jsonl`, and `samples.npz`.
4. Artifact files are schema/shape validated before command success.

Evidence: `flowmh/cli.py`, `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`.

### Scenario 5: Failure path (invalid input boundary)

1. User passes invalid init shape or invalid config values.
2. Sampler/target validators raise `ValueError` before long execution.
3. Caller must fix config/shape and rerun.

Evidence: `flowmh/sampler/mala_sampler.py`, `flowmh/sampler/mfm_sampler.py`, `flowmh/targets/toy.py`, `flowmh/targets/mixture.py`.

## Deployment and Trust Boundaries

### Deployment topology (current)

- Local development machine (primary runtime).
- Optional CI runner on GitHub Actions for automated checks.
- No network service boundary in current implementation.

### Trust boundaries

- Trusted code boundary: repository source + local runtime environment.
- Untrusted boundary: arbitrary checkpoint files loaded via pickle (must not be untrusted input).
- User function boundary: user-supplied `log_prob` functions can execute arbitrary code in process.

## Cross-Cutting Concepts

### Security

- Checkpoint loading uses pickle; docs and README warn against untrusted files.
- No runtime secrets management subsystem is currently implemented; keep integrations opt-in only.

### Observability

- Current observability is test/report-centric plus returned tensors (`betas`, acceptance rates, losses).
- Structured runtime logging and metrics sinks are planned but not yet integrated into sampler code.

### Reliability

- Deterministic PRNG threading is explicit.
- Acceptance logic is log-space to reduce overflow risk.
- Config/shape validation fails fast for common boundary errors.

### Consistency and docs discipline

- CI guardrails enforce docs updates for production/test changes.
- Architecture coherence checklist/report act as periodic design-gate controls.

### Performance

- ODE solves and CNF operations dominate runtime cost.
- Global-step schedule (`kq`) controls expensive global proposal frequency.

## Risks and Technical Debt

- Docs/runtime drift risk: logging/telemetry sink plans can drift from implementation if deferred scope is not clearly tagged.
- Architecture drift risk: without periodic coherence updates, boundary docs can diverge from package layout.
- Checkpoint safety debt: pickle portability/safety limits broader distribution use cases.
- Diagnostics integration debt: diagnostics helpers exist but are not first-class outputs in sampler orchestration.
- Observability sink debt: structured runtime logging/tracing is still not integrated into sampler runtime.
