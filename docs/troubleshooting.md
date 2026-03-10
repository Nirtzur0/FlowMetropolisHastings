# Troubleshooting

This page maps common symptoms to likely causes and fixes.

## `ruff check .` still fails on `project-prompts/` files

Likely cause:
- local Ruff config is stale or was overridden.

Fix:
- verify `project-prompts` appears in `[tool.ruff].exclude` in `pyproject.toml`.
- rerun:

```bash
ruff check .
ruff format --check .
```

If needed, run temporary scoped checks:

```bash
ruff check flowmh tests scripts
ruff format --check flowmh tests scripts
```

## `ValueError: init_positions must be [n_chains, dim]`

Likely cause:
- Initial position shape does not match `RunConfig`.

Fix:
- Ensure `init_positions.shape == (cfg.n_chains, dim)`.
- See shape checks in `flowmh/sampler/mala_sampler.py`.

## `ValueError` from MFM config validation

Likely cause:
- Invalid values for `n_steps`, `n_chains`, `dim`, `kq`, `local_step_size`, or `checkpoint_every`.

Fix:
- Check constraints in `flowmh/sampler/mfm_sampler.py::_validate_cfg`.

## Resume/checkpoint load issues

Likely cause:
- Missing checkpoint file path or incompatible payload.

Fix:
- Verify path exists and file is from this project run.
- Do not load untrusted pickle files.

## Slow tests or long JAX compile time

Likely cause:
- integration/e2e tests include compiled paths.

Fix:
- Run fast subset first:

```bash
pytest -m "unit and not slow"
```

Then move to integration/e2e markers.

## `python3 scripts/run_mfm_mixture_example.py` is slow on first run

Likely cause:
- JAX compilation warm-up for sampler/flow paths.

Fix:
- Wait for first-run compilation to complete, then rerun (subsequent runs are usually faster).
- For a faster smoke run, reduce workload:

```bash
python3 scripts/run_mfm_mixture_example.py --n-steps 10 --n-chains 8
```

## `ModuleNotFoundError: No module named 'flowmh'` when running the contributor example

Likely cause:
- Editable install was not completed in this environment.

Fix:

```bash
python3 -m pip install -e ".[dev]"
python3 scripts/run_mfm_mixture_example.py
```

## Typecheck/import errors

Likely cause:
- dev extras not installed.

Fix:

```bash
python3 -m pip install -e ".[dev]"
pyright
```

## `pytest` fails before collecting tests with plugin import/type errors

Likely cause:
- globally installed pytest plugins are auto-loaded and incompatible with the current local Python environment.

Fix:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Then investigate the offending global plugin package and either upgrade/downgrade it or keep plugin autoload disabled for local runs.

## `flowmh run --config ...` returns `CLI configuration error`

Likely causes:
- invalid JSON in config file
- missing required fields (for example `target.dim` when `target.kind` is `std_normal`)
- invalid ranges (for example `local_step_size <= 0`, `n_steps < 1`)

Fix:
- validate against `docs/reference/cli.md` and `docs/reference/configuration.md`
- rerun with a minimal known-good config shape from CLI docs
