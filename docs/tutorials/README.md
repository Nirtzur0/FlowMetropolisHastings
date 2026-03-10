# Tutorials

## Tutorial: Run MFM End-to-End and Validate It

Outcome: run the MFM pipeline and confirm behavior using repository tests.

### Step 1: install dev environment

```bash
python3 -m pip install -e ".[dev]"
```

### Step 2: run one focused integration flow

```bash
pytest -m integration -q tests/integration/sampler/test_run_mfm_gaussian.py
```

You should see a passing test that exercises `run_mfm` end-to-end.

### Step 3: run checkpoint/resume verification

```bash
pytest -m integration -q tests/integration/sampler/test_mfm_checkpoint_resume.py
```

You should see the checkpoint resume path verified against continuation behavior.

### Step 4: run full suite when ready

```bash
pytest -q
```

### Checkpoints and troubleshooting

- If JAX compile time is high, run only target markers first (`unit`, then `integration`).
- If tests fail due environment drift, compare commands with `.github/workflows/ci.yml`.

Related docs:
- `docs/how_to/run_end_to_end.md`
- `docs/how_to/interpret_outputs.md`
- `docs/troubleshooting.md`
