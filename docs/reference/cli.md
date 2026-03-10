# CLI Reference

## Command surface

FlowMH ships a first-class CLI entrypoint:

```bash
flowmh run --config <path/to/config.json>
```

Equivalent module invocation:

```bash
python3 -m flowmh.cli run --config <path/to/config.json>
```

Evidence:
- `flowmh/cli.py`
- `pyproject.toml` (`[project.scripts] flowmh = "flowmh.cli:main"`)

## Subcommands

### `run`

Run the MFM sampler from a JSON config and write artifact files:
- `config.json`
- `metrics.jsonl`
- `samples.npz`

Default behavior:
- validates input config via `CLIRunConfig`
- resolves target + sampler config
- executes `run_mfm`
- validates written artifacts against schema/contract checks

Evidence:
- `flowmh/artifacts/schemas.py`
- `flowmh/artifacts/io.py`

## Config file shape

Minimal example:

```json
{
  "seed": 0,
  "output_dir": "./artifacts/demo_run",
  "target": { "kind": "std_normal", "dim": 2 },
  "mfm": {
    "n_steps": 10,
    "n_chains": 8,
    "kq": 3,
    "local_step_size": 0.1,
    "enable_tempering": true,
    "ess_frac": 0.9,
    "max_bisect_iter": 20,
    "global_kernel_kind": "rwmh",
    "checkpoint_every": 0
  }
}
```

Supported targets:
- `std_normal` (requires `target.dim`)
- `mixture_4` (built-in 4-mode 2D Gaussian mixture; `target.dim` must be omitted or `2`)

## Exit codes

- `0`: success
- `1`: run-time failure during execution or artifact writing
- `2`: CLI usage/config validation error

## Contract verification

CLI artifact contract is tested by:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -m e2e -q tests/e2e/data_contracts/test_cli_artifact_outputs.py
```
