# Architecture (Explanation)

This page explains how the system is organized and why.

## High-level shape

FlowMH is a library-first architecture built around three execution entrypoints:
- `run_mala` for local MCMC,
- `run_mfm` for the full MFM loop.
- `flowmh run --config ...` for CLI-driven MFM runs with artifact export.

The runtime combines:
- local kernel transitions,
- optional tempering,
- flow-informed global transitions,
- optional checkpoint persistence.

## Why this structure

The repository optimizes for:
- algorithm clarity,
- testability,
- reproducibility.

That is why modules are split by responsibility (`sampler`, `kernels`, `flow`, `tempering`, `targets`, `transforms`, `checkpointing`) and tied to explicit tests/CI checks.

## Where to find the canonical architecture

- `docs/manifest/01_architecture.md` (full C4/arc42-inspired architecture baseline)
- `docs/implementation/checklists/00_architecture_coherence.md` (current drift and readiness)
- `docs/implementation/reports/architecture_coherence_report.md` (verdict and risks)

## Current architecture risks

- Structured logging/tracing sinks remain deferred; current observability is signal-by-contract rather than sink-integrated.
- Lint command scoping requires Ruff excludes for submodule-heavy worktrees.

These are tracked as open items in the coherence checklist/report.
