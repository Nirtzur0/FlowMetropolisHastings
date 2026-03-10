# Runbook

This page is the canonical command map for local development and verification.

## Command Map

### `DEV-01` Install (dev environment)

```bash
python3 -m pip install -e ".[dev]"
```

Source: `README.md`, `.github/workflows/ci.yml`.

### `DEV-02` Lint

```bash
ruff check .
```

Source: `.github/workflows/ci.yml`.

Note: `project-prompts` is excluded via Ruff config in `pyproject.toml`, so this command targets repo-owned code.

### `DEV-03` Format check

```bash
ruff format --check .
```

Source: `.github/workflows/ci.yml`.

### `DEV-04` Typecheck

```bash
pyright
```

Source: `.github/workflows/ci.yml`.

### `DEV-05` Test (full)

```bash
pytest -q
```

Source: `.github/workflows/ci.yml` (uses `pytest`; local runbook uses `-q` for concise output).

Environment note:
- If local global pytest plugins break startup (for example incompatible third-party plugin versions), run:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

### `DEV-06` Fast unit subset

```bash
pytest -m "unit and not slow"
```

Source: `README.md`, marker config in `pyproject.toml`.

### `DEV-07` Integration subset

```bash
pytest -m integration
```

Source: `README.md`.

### `DEV-08` E2E subset

```bash
pytest -m e2e
```

Source: `README.md`.

### `DEV-09` Contributor example run

```bash
python3 scripts/run_mfm_mixture_example.py
```

Source: `README.md`, `CONTRIBUTING.md`.

### `DEV-10` Observability e2e output sanity

```bash
pytest -m e2e -q tests/e2e/data_contracts/test_end_to_end_output_sanity.py
```

Source: `tests/e2e/data_contracts/test_end_to_end_output_sanity.py`.

### `DEV-11` Tempering invariant checks

```bash
pytest -m unit -q tests/unit/tempering/test_ess.py
```

Source: `tests/unit/tempering/test_ess.py`.

### `DEV-12` Checkpoint payload contract checks

```bash
pytest -m integration -q tests/integration/data_contracts/test_boundary_payload_contracts.py
```

Source: `tests/integration/data_contracts/test_boundary_payload_contracts.py`.

### `DEV-13` Checkpoint resume boundary checks

```bash
pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py
```

Source: `tests/integration/data_contracts/test_persistence_contracts.py`.

Includes unsupported checkpoint envelope `schema_version` rejection coverage.

### `DEV-19` Checkpoint migration contract checks

```bash
pytest -m integration -q tests/integration/data_contracts/test_persistence_contracts.py
```

Source: `tests/integration/data_contracts/test_persistence_contracts.py`, `.github/workflows/release.yml`.

### `DEV-14` Paper-derived diagnostics parity check

```bash
pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

Source: `tests/integration/diagnostics/test_paper_parity_metrics.py`, `docs/artifacts/index.json` (`art-001-mfm-paper-neurips-2024`).

### `DEV-17` Diagnostics threshold policy gate (release-facing)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/tempering/test_ess.py::test_next_beta_from_ess__policy_target_frac_0p70__stays_within_release_band
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m integration -q tests/integration/diagnostics/test_paper_parity_metrics.py
```

Source: `docs/manifest/10_testing.md`, `tests/unit/tempering/test_ess.py`, `tests/integration/diagnostics/test_paper_parity_metrics.py`.

### `DEV-18` Artifact compatibility contracts (`v1`)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m unit -q tests/unit/artifacts/test_schemas.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py::test_cli_artifacts__additive_fields__remain_loadable
```

Source: `tests/unit/artifacts/test_schemas.py`, `tests/e2e/data_contracts/test_cli_artifact_outputs.py`, `docs/reference/data_formats.md`.

### `DEV-15` CLI run with artifact export

```bash
flowmh run --config path/to/config.json
```

Equivalent:

```bash
python3 -m flowmh.cli run --config path/to/config.json
```

Source: `flowmh/cli.py`, `pyproject.toml`.

### `DEV-16` CLI artifact contract e2e

```bash
pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py
```

Source: `tests/e2e/data_contracts/test_cli_artifact_outputs.py`.

## Current Workflows

### Run MALA

Use API entrypoint `flowmh.run_mala`.

### Run MFM

Use API entrypoint `flowmh.run_mfm`.

### Run MFM via CLI with exported artifacts

1. Create a JSON run config (see `docs/reference/cli.md`).
2. Run `flowmh run --config <config.json>`.
3. Inspect `config.json`, `metrics.jsonl`, and `samples.npz` under the configured output directory.

### Run contributor example script

Use `scripts/run_mfm_mixture_example.py` for a canonical onboarding smoke run on the built-in 4-mode mixture target.

### Resume from checkpoint

Set `checkpoint_dir` and `checkpoint_every` in `MFMConfig`, then pass `resume_from` path to `run_mfm`.

Checkpoint migration behavior (current scope):
- legacy pre-envelope checkpoints are normalized through the legacy migration hook.
- `v1` envelope checkpoints are normalized through the `v1` migration hook.
- unsupported envelope schema versions fail fast unless a migrator is registered through `register_mfm_checkpoint_payload_migrator(...)`.

### Triage runtime signal regressions

Use:
- `DEV-10` for output shape/range/missingness contracts.
- `DEV-11` for ESS-tempering behavior checks.
- `DEV-12` and `DEV-13` for checkpoint payload/resume behavior.
- `DEV-19` for checkpoint migration-hook behavior and migration contract enforcement.
- `DEV-14` for paper-derived diagnostics ordering parity checks.
- `DEV-17` for release-facing ESS/KSD/MMD threshold gates.

## Environment Variables

Current runtime does not require project-specific env vars for core sampler execution.

Documented env vars in older planning docs (for example artifact directory or external integrations) are deferred until those surfaces are implemented.

## Scope Notes

- First-class CLI support is available for MFM runs with artifact export (`flowmh run --config ...`).
- API snippets in `README.md` and `docs/getting_started/quickstart.md` remain the canonical path for programmatic usage.
- Contributor onboarding includes a runnable script path: `python3 scripts/run_mfm_mixture_example.py`.
