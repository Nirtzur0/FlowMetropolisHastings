# How-To: Interpret Outputs

## MALA outputs

`run_mala` returns `MALAResult` with:

- `samples`: `[n_steps, n_chains, dim]`
- `acceptance_rate`: scalar

Interpretation:

- `samples` are the chain states over time.
- `acceptance_rate` too close to `0` or `1` can indicate poor step-size tuning.

## MFM outputs

`run_mfm` returns `MFMResult` with:

- `samples`: `[n_steps, n_chains, dim]`
- `betas`: `[n_steps]`
- `flow_losses`: `[n_steps]`
- `local_accept_rate`: `[n_steps]`
- `global_accept_rate`: `[n_steps]`

Interpretation:

- `betas` should stay within `[0, 1]` and typically move toward `1`.
- `flow_losses` should remain finite.
- `local_accept_rate` and `global_accept_rate` may contain `NaN` on steps where that kernel was not applied.

## Signal-to-Source Map

| Signal | Where it is produced | Interpretation contract |
| --- | --- | --- |
| `acceptance_rate` | `flowmh/sampler/mala_sampler.py` | scalar acceptance summary for MALA |
| `betas` | `flowmh/sampler/mfm_sampler.py`, `flowmh/tempering/ess.py` | tempering progression in `[0, 1]` |
| `flow_losses` | `flowmh/sampler/mfm_sampler.py`, `flowmh/flow/training.py` | per-step flow-training signal; should stay finite |
| `local_accept_rate` | `flowmh/sampler/mfm_sampler.py` | local-kernel acceptance signal; `NaN` on global steps |
| `global_accept_rate` | `flowmh/sampler/mfm_sampler.py` | global-kernel acceptance signal; `NaN` on local steps |
| `metrics.jsonl` (`MetricRecord`) | `flowmh/cli.py`, `flowmh/artifacts/io.py` | persisted per-step summary for CLI runs |

See also: `docs/manifest/07_observability.md`.

## Sanity checks

Use existing data-contract tests:

```bash
pytest -m e2e -q tests/e2e/data_contracts/test_end_to_end_output_sanity.py
pytest -m unit -q tests/unit/data_contracts
```

Additional observability-focused checks:

```bash
pytest -m unit -q tests/unit/tempering/test_ess.py
pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py
pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py
```

Paper-derived diagnostics parity check (`art-001-mfm-paper-neurips-2024`):

```bash
pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

Release-facing diagnostics threshold gate:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

Current threshold policy values are listed in `docs/manifest/10_testing.md`.

## Output caveats

- This repository returns in-memory tensors and supports CLI artifact export (`config.json`, `metrics.jsonl`, `samples.npz`) for MFM runs.
- First-class runtime logging/timing/tracing sinks are deferred (tracked under `NN2` in `docs/implementation/checklists/00_architecture_coherence.md`).
