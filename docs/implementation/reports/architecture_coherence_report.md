# Architecture Coherence Report (Prompt-04)

Date: 2026-02-08 (updated after follow-up packet)

## 1) Current Architecture Snapshot (Lean Profile)

Architecture, contracts, and data-model docs now map directly to implemented runtime boundaries.

Status: **coherent for current implementation scope**.

## 2) Diagram-to-Repo Mapping Table

| Architecture Element | Repo Evidence | Status |
| --- | --- | --- |
| Public API (`run_mala`, `run_mfm`) | `flowmh/__init__.py`, `flowmh/sampler/` | Mapped |
| Local/global kernels | `flowmh/kernels/mala.py`, `flowmh/kernels/global_flow.py` | Mapped |
| CNF + training | `flowmh/flow/cnf.py`, `flowmh/flow/training.py` | Mapped |
| Tempering | `flowmh/tempering/ess.py` | Mapped |
| Target/transform boundary | `flowmh/targets/`, `flowmh/transforms/` | Mapped |
| Persistence boundary | `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py` | Mapped |
| Diagnostics boundary | `flowmh/diagnostics/` | Partially integrated |
| CLI/artifact boundary | Explicitly documented as deferred scope | Coherent (deferred) |

## 3) Key Mismatches, Decisions, and Open Risks

### Resolved mismatches

- Manifest scope drift around CLI/artifact current-state claims is resolved.
- Ruff command scope drift with submodule presence is resolved.

### Open risks

- Release automation workflow is still missing.
- `LICENSE` file is still missing.
- Checkpoint format remains pickle-only.

## 4) Verification Command Evidence

Executed in this packet:

- `ruff check .` -> pass
- `ruff format --check .` -> pass
- `pyright` -> pass
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q` -> pass

## 5) Readiness Verdict and Rationale

Verdict: **GO**

Rationale:
- All architecture coherence drift items for implemented runtime scope are now resolved.
- Remaining items are release/process improvements, not blockers for architecture coherence itself.

## 6) Now Next Actions / Not now Deferred Items

### Now

1. Complete release automation and legal baseline (`LICENSE`, release workflow).
2. Keep release-readiness checklist synchronized with CI reality.

### Not now

1. Full CLI/artifact subsystem implementation.
2. Runtime observability sink integration.
3. Checkpoint serialization redesign away from pickle.
