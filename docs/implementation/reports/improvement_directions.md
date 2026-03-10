# Improvement Directions Report (Prompt-14)

Date: 2026-02-09 (post Prompt-03 B26 alignment confirmation; post-B26 improvement-direction reroute)

## Current-State Snapshot (Evidence-Backed)

### Objective Alignment

- Core objective remains unchanged: library-first MFM sampling with reproducible API/CLI workflows and explicit quality gates.
  - Evidence: `docs/manifest/00_overview.md`, `README.md`.
- Governance/routing guardrails remain operational and synchronized:
  - deferred-policy metadata consistency (`B19`), routing anti-loop (`B21`), deferred-policy review-date freshness (`B22`), and checkpoint migrator registration hardening (`B23`).
  - Evidence: `scripts/ci_guardrails.py`, `.github/workflows/ci.yml`, `docs/manifest/11_ci.md`, `flowmh/checkpointing/pickle_ckpt.py`.

### Capability Coverage

- Completed capability clusters:
  - runtime/API/CLI flows, diagnostics thresholds, artifact/checkpoint compatibility contracts.
  - release/readiness governance synchronization and anti-loop prompt routing enforcement.
  - checkpoint migration closure for missing `flow_fourier_random`, including deterministic fallback behavior for migrated payloads (`B24`, `B25`), plus explicit terminal/out-of-range resume boundary semantics (`B26`).
  - Evidence: `docs/manifest/10_testing.md`, `docs/reference/release_workflow.md`, `tests/integration/data_contracts/test_persistence_contracts.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`.
- Remaining meaningful gap cluster:
  - resume path trusts checkpoint `step` payload type/shape without explicit validation; malformed payloads can produce misleading resume behavior.
  - Evidence: `flowmh/sampler/mfm_sampler.py` (casts `ckpt_model.step`), `tests/integration/data_contracts/test_persistence_contracts.py` (no explicit invalid-step tests), `docs/reference/data_formats.md`.

### Architecture / Testing / Release / Docs Posture

- Alignment remains `ALIGNED` after B25 closure and post-B25 reroute/alignment sequencing.
  - Evidence: `docs/implementation/reports/alignment_review.md`, `docs/implementation/checklists/07_alignment_review.md`.
- Checkpoint migration hooks and resume boundary semantics are now explicit and contract-tested.
  - Evidence: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`.
- Package-index publication remains policy-triggered defer scope.
  - Evidence: `docs/reference/release_workflow.md`, `docs/implementation/checklists/02_milestones.md`.

## Opportunity Inventory

| ID | Direction | Type | Evidence | Gap | Impact | Confidence | Effort | Deferral Risk | Suggested Prompt Chain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B27` | Validate checkpoint `step` payload type/shape before resume | runtime/contracts | `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `docs/reference/data_formats.md` | currently casts `ckpt_model.step` without explicit type/range validation | M | H | S | M | `prompt-02 -> prompt-07 -> prompt-03` |
| `B26` | Define terminal-resume boundary contract for `run_mfm` | runtime/contracts | `flowmh/sampler/mfm_sampler.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md`, `docs/manifest/05_data_model.md` | closed in Packet 65 (`prompt-02`) with explicit terminal no-op semantics and out-of-range failure contract | H | H | S | L | `prompt-02 -> prompt-07 -> prompt-03` |
| `B25` | Codify deterministic fallback contract for migrated checkpoints missing `flow_fourier_random` | runtime/contracts | `flowmh/sampler/mfm_sampler.py`, `tests/integration/data_contracts/test_persistence_contracts.py`, `tests/integration/sampler/test_mfm_checkpoint_resume.py`, `docs/reference/data_formats.md` | closed in Packet 61 (`prompt-02`) with explicit checkpoint-key fallback derivation + repeated-resume determinism contracts | M | M | S | L | `prompt-02 -> prompt-03` |
| `B10` | Expand package-index publish automation | release/distribution | `docs/reference/release_workflow.md`, `.github/workflows/release.yml` | still deferred by policy trigger | M | H | M | L | `prompt-11 -> prompt-02 -> prompt-03` |

## Selected Directions (Current)

### B27: Checkpoint Step Validation Contract for `run_mfm`

- Outcome statement: checkpoint resume rejects invalid `step` payloads (non-integer, negative, or non-scalar) with explicit error semantics before computing `start_step`.
- Why now: resume relies on `int(ckpt_model.step)`; malformed payloads can silently coerce and lead to confusing resume behavior.
- Implementation surface (files/areas):
  - `flowmh/sampler/mfm_sampler.py`
  - `tests/integration/data_contracts/test_persistence_contracts.py`
  - `docs/reference/data_formats.md`
  - `docs/manifest/05_data_model.md`
- Integration dependencies:
  - `init_mfm(...)` resume step derivation (`start_step = checkpoint_step + 1`).
  - existing checkpoint envelope/migration validation path in `flowmh/checkpointing/pickle_ckpt.py`.
- Testing strategy:
  - add integration coverage for invalid checkpoint `step` payloads (non-int scalar, negative, non-scalar) raising clear `ValueError`.
- Observability/release/doc updates needed:
  - document checkpoint step validation contract in checkpoint data-format/model references.
- Done signal:
  - invalid `step` payloads fail fast with explicit errors; valid integer steps resume as before; contract is documented and tested.
- Status:
  - **selected for next Prompt-02 packet** (Packet 69).

### B26: Terminal-Resume Boundary Contract for `run_mfm`

- Outcome statement: resume behavior is explicit and safe when checkpoint step is at or beyond configured `n_steps`.
- Why now: this was the highest-confidence open runtime contract gap after B25; now closed but retained as context for B27.
- Implementation surface (files/areas):
  - `flowmh/sampler/mfm_sampler.py`
  - `tests/integration/sampler/test_mfm_checkpoint_resume.py`
  - `docs/reference/data_formats.md`
  - `docs/manifest/05_data_model.md`
- Integration dependencies:
  - `init_mfm(...)` resume step derivation (`start_step = checkpoint_step + 1`).
  - existing checkpoint envelope/migration validation path in `flowmh/checkpointing/pickle_ckpt.py`.
- Testing strategy:
  - integration coverage for terminal checkpoint resume behavior (`checkpoint_step == n_steps`).
  - integration coverage for out-of-range resume intent (`checkpoint_step > n_steps`).
- Observability/release/doc updates needed:
  - document terminal-resume contract in checkpoint data-format/model references.
- Done signal:
  - no-remaining-step resume paths are deterministic and do not fail with stack-time errors; boundary semantics are contract-tested and documented.
- Status:
  - **completed in Prompt-02 packet** (Packet 65).

### B25: Deterministic Fallback Contract for Missing `flow_fourier_random`

- Outcome statement: fallback regeneration for migrated checkpoints missing `flow_fourier_random` is deterministic and explicitly contract-tested/documented.
- Why now: already closed in the previous implementation packet; retained here as predecessor context for B26.
- Implementation surface (files/areas):
  - `flowmh/sampler/mfm_sampler.py`
  - `tests/integration/data_contracts/test_persistence_contracts.py`
  - `tests/integration/sampler/test_mfm_checkpoint_resume.py`
  - `docs/reference/data_formats.md`
  - `docs/manifest/05_data_model.md`
- Done signal:
  - repeated resumes from the same missing-`flow_fourier_random` migrated payload produce deterministic fallback behavior under fixed seed/runtime.
- Status:
  - **completed in Prompt-02 packet** (Packet 61).

### B10: Package-Index Publish Expansion (Policy Triggered)

- Outcome statement: trusted publishing for package index is enabled only when policy trigger is met.
- Why now: remains deferred; keep explicit scope boundary and synchronized metadata.
- Implementation surface (files/areas):
  - `.github/workflows/release.yml`
  - `docs/reference/release_workflow.md`
  - `docs/implementation/checklists/06_release_readiness.md`
- Integration dependencies:
  - policy decision event and maintainer ownership.
- Testing strategy:
  - docs/workflow consistency review plus tagged dry-run evidence path once enabled.
- Observability/release/doc updates needed:
  - release readiness and CI manifest updates.
- Done signal:
  - trusted-publish path is documented and executable, or policy remains explicitly deferred with synchronized metadata.

## Packeting Plan

- Appetite: **small**

### Now (Packet 1, bounded 1-3 items)

1. Implement `B27` checkpoint `step` validation contract (`prompt-02`).

### Next (Packet 2)

1. Run post-implementation reroute bridge (`prompt-07`) if needed before alignment rerun.

### Not now

- `B10` package-index publish automation (policy-triggered optional packet).

## Execution Update

- Completed in this packet:
  - refreshed improvement directions after post-B26 alignment confirmation.
  - selected `B27` checkpoint step validation as the next bounded implementation bet.
- Next packet recommendation:
  - `prompt-02-app-development-playbook` scoped to `B27` checkpoint step validation contract implementation.

## Assumptions

- Assumption A1: deferred-policy metadata fields remain canonical (`owner`, `trigger`, `review date`) across release-governance docs.
- Assumption A2: guardrail checks remain deterministic and lightweight in CI/local runs.
- Assumption A3: package-index distribution remains out of scope unless the documented policy trigger is met.
- Assumption A4: checkpoint step values should be strict integers to avoid implicit coercion in resume paths.
