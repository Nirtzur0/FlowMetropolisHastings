# Design Decisions (Explanation)

This page summarizes the most important architecture and product decisions.

## Core decisions

- Library-first MVP instead of service-first architecture.
- JAX/Flax/Optax stack for autodiff-first sampler implementation.
- Marker-structured pytest suite (`unit`, `integration`, `e2e`, `slow`).
- Architecture coherence as a periodic design gate.

## Decision records

Canonical ADR-style records live in:
- `docs/manifest/03_decisions.md`

Key ADRs include:
- `ADR-0001`: library-first MVP scope
- `ADR-0002`: JAX as core backend
- `ADR-0003`: build-vs-buy boundaries for CNF/MCMC components
- `ADR-0004`: test suite architecture intent
- `ADR-0005`: legacy folder removal
- `ADR-0006`: architecture coherence baseline aligned to implemented runtime boundaries
- `ADR-0007`: CLI artifact export MVP contract design

## How to add a new decision

1. Add an ADR section in `docs/manifest/03_decisions.md`.
2. Include context, decision, alternatives, and consequences.
3. Link affected implementation docs/checklists.
