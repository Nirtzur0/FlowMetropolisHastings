# How-To: Run End-to-End

This repository is library-first, so "end-to-end" means executing a real sampler flow and validating runtime artifacts and tests.

## 1) Install dependencies

```bash
python3 -m pip install -e ".[dev]"
```

## 2) Run integration sampler flows

```bash
pytest -m integration -q tests/integration/sampler/test_run_mala_gaussian.py
pytest -m integration -q tests/integration/sampler/test_run_mfm_gaussian.py
pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py
```

These tests cover local sampling, MFM flow, and checkpoint/resume boundaries.

## 3) Run the CLI artifact flow

Create a run config file (example shape in `docs/reference/cli.md`), then execute:

```bash
flowmh run --config path/to/config.json
```

Validate artifact contracts:

```bash
pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py
```

## 4) Run full quality gate

```bash
ruff check .
ruff format --check .
pyright
pytest -q
```

## 5) Optional marker-based run matrix

```bash
pytest -m "unit and not slow"
pytest -m integration
pytest -m e2e
```

Marker source: `pyproject.toml`.
