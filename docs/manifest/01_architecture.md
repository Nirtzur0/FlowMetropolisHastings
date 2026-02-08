# Architecture

This document is the source of truth for module boundaries and data flow.

## High-Level Modules

Library-first architecture (no service required in MVP):

- `targets/`: Target distributions and boundary wrappers.
- `transforms/`: Constrained/unconstrained parameter transforms (bijectors).
- `kernels/local/`: Local MCMC kernels (MALA, optionally HMC).
- `flow/`: CNF vector-field model and ODE integration utilities.
- `kernels/global/`: Flow-informed global transition kernels (IMH/RWMH/CIS variants).
- `tempering/`: ESS-based tempering schedule and weight calculations.
- `sampler/`: Orchestrator implementing Algorithm 1 (MFM loop, schedules, adaptation).
- `diagnostics/`: KSD/MMD/ESS/autocorr, run summaries.
- `checkpointing/`: Save/resume for long runs.
- `logging/`: Structured logging and optional integrations (e.g. W&B) via callbacks.

## Data Flow (Conceptual)

1. User defines a `Target` (log_prob, optional transforms) and an `MFMConfig`.
2. `Sampler` initializes N chains from an initialization distribution (or user-provided init).
3. Each step:
   - update `beta` via ESS tempering (if enabled),
   - take local steps with kernel `Q` (MALA/HMC),
   - take global step with flow-informed kernel `P` every `kQ` steps,
   - update CNF parameters `theta` by optimizing a Monte Carlo estimate of the FM objective.
4. Emit samples + diagnostics + checkpoints.

## Reliability Strategy

- Fail-fast on NaNs/infs by default; allow “reduce step size + continue” policy as an option.
- Deterministic seeding; all randomness flows from an explicit JAX PRNG key.
- Checkpoint/resume as a first-class feature for long jobs.

