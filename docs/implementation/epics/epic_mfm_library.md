# Epic: MFM Library (Core)

## Goal

Deliver a production-grade, library-first implementation of Markovian Flow Matching usable on real inference problems.

## Scope

- Stable `Target` and `Sampler` APIs
- Local kernel(s): MALA in MVP
- CNF model + FM training loop + ODE integration
- Flow-informed global kernel(s)
- ESS tempering schedule
- Diagnostics + artifacts + checkpoint/resume

## Checklist

- [ ] Define `Target` protocol and validated configs (Pydantic).
  - AC: configs serialize/deserialize; targets support PyTrees.
  - Verify: `pytest -q`, `pyright`
  - Files: TBD
  - Docs: `docs/manifest/04_api_contracts.md`
  - Alternatives: attrs/dataclasses only

- [ ] Implement local kernel (MALA) with stable log-space acceptance.
  - AC: Gaussian sanity checks pass; no overflow on extreme log-prob values.
  - Verify: `pytest -q`
  - Files: TBD
  - Docs: `docs/manifest/10_testing.md`
  - Alternatives: direct BlackJAX dependency

- [ ] Implement CNF model + ODE wrapper with HTE divergence.
  - AC: forward/inverse round-trip tests pass on synthetic vector fields.
  - Verify: `pytest -q`
  - Files: TBD
  - Docs: `docs/manifest/01_architecture.md`
  - Alternatives: exact jacobian trace in low-d only

- [ ] Implement global kernel + tempering schedule.
  - AC: toy multimodal target shows improved mixing vs local-only.
  - Verify: `pytest -q`
  - Files: TBD
  - Docs: `docs/manifest/01_architecture.md`
  - Alternatives: fixed tempering ladder

