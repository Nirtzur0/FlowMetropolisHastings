# Observability

## Scope

FlowMH is currently observability-by-contract: runtime signals are exposed through sampler return values and checkpoint payloads, then validated by tests.

Not implemented yet:
- first-class structured runtime logging sink
- first-class timings/tracing sink
- external metrics backends (for example W&B/TensorBoard)

## Implemented Signal Matrix (Evidence-Backed)

| Signal | Status | Runtime surface | Contract | Source evidence | Verification evidence |
| --- | --- | --- | --- | --- | --- |
| MALA acceptance | Implemented | `MALAResult.acceptance_rate` | scalar in `[0, 1]` | `flowmh/sampler/mala_sampler.py` | `tests/unit/data_contracts/test_required_fields.py`, `tests/unit/data_contracts/test_value_ranges.py` |
| MFM tempering progression | Implemented | `MFMResult.betas` | per-step array in `[0, 1]` | `flowmh/sampler/mfm_sampler.py`, `flowmh/tempering/ess.py` | `tests/unit/tempering/test_ess.py`, `tests/e2e/data_contracts/test_end_to_end_output_sanity.py` |
| MFM flow training loss | Implemented | `MFMResult.flow_losses` | per-step array, finite required | `flowmh/sampler/mfm_sampler.py`, `flowmh/flow/training.py` | `tests/e2e/data_contracts/test_end_to_end_output_sanity.py` |
| MFM local acceptance | Implemented | `MFMResult.local_accept_rate` | per-step array in `[0, 1]` where finite; `NaN` on global-kernel steps | `flowmh/sampler/mfm_sampler.py` | `tests/e2e/data_contracts/test_end_to_end_output_sanity.py` |
| MFM global acceptance | Implemented | `MFMResult.global_accept_rate` | per-step array in `[0, 1]` where finite; `NaN` on local-kernel steps | `flowmh/sampler/mfm_sampler.py` | `tests/e2e/data_contracts/test_end_to_end_output_sanity.py` |
| CLI step metrics artifact | Implemented | `metrics.jsonl` (`MetricRecord`) | per-step `beta`/`flow_loss`/acceptance fields schema-validated | `flowmh/cli.py`, `flowmh/artifacts/schemas.py`, `flowmh/artifacts/io.py` | `tests/e2e/data_contracts/test_cli_artifact_outputs.py` |
| Checkpoint payload integrity | Implemented | `mfm_step_<step>.pkl` versioned envelope + payload fields | envelope fields present, required payload keys present, resume path validated | `flowmh/sampler/mfm_sampler.py`, `flowmh/checkpointing/pickle_ckpt.py` | `tests/integration/data_contracts/test_boundary_payload_contracts.py`, `tests/integration/data_contracts/test_persistence_contracts.py` |
| Post-hoc discrepancy diagnostics | Implemented (library utilities) | `ksd_imq_u_stat`, `mmd_rbf` | callable metrics over sample tensors | `flowmh/diagnostics/ksd.py`, `flowmh/diagnostics/mmd.py` | `tests/integration/diagnostics/test_paper_parity_metrics.py` |

## Known Missingness Semantics

- `MFMResult.local_accept_rate` is `NaN` on global-kernel steps.
- `MFMResult.global_accept_rate` is `NaN` on local-kernel steps.

This is expected by design because kernels alternate by cadence (`kq`); see `flowmh/sampler/mfm_sampler.py`.

## Deferred Signals (Explicit Tags)

| Deferred signal | Current status | Deferred tag | Tracking evidence |
| --- | --- | --- | --- |
| Structured per-step logs (`run_id`, `step`, `beta`, acceptance, loss) | Not implemented | `NN2` | `docs/implementation/checklists/00_architecture_coherence.md` |
| Wall-clock timing metrics (per-step and aggregate) | Not implemented | `NN2` | `docs/implementation/checklists/00_architecture_coherence.md` |
| First-class callback/sink integration (for example W&B/TensorBoard) | Not implemented | `NN2` | `docs/implementation/checklists/00_architecture_coherence.md` |
| Optional OpenTelemetry tracing | Not implemented | `NN2` | `docs/implementation/checklists/00_architecture_coherence.md` |

## Triage Command Path

Use command IDs from `docs/manifest/09_runbook.md`:
- `DEV-10`: e2e output sanity contract
- `DEV-11`: tempering invariants
- `DEV-12`: checkpoint contract integrity
- `DEV-13`: checkpoint resume boundary
- `DEV-14`: paper-derived diagnostics parity
- `DEV-16`: CLI artifact contract

These are the canonical runtime-signal checks until first-class logging/metrics sinks are implemented.
