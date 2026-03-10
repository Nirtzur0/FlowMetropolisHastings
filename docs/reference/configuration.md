# Configuration Reference

All configuration types are defined in `flowmh/config.py`.

## Local sampler configs

| Type | Field | Type | Default / Constraint |
| --- | --- | --- | --- |
| `MALAConfig` | `step_size` | `float` | `> 0` |
| `RunConfig` | `n_steps` | `int` | `>= 1` |
| `RunConfig` | `n_chains` | `int` | `>= 1` |
| `RunConfig` | `mala` | `MALAConfig` | required |

## MFM configs

| Type | Field | Type | Default / Constraint |
| --- | --- | --- | --- |
| `MFMConfig` | `n_steps` | `int` | required |
| `MFMConfig` | `n_chains` | `int` | required |
| `MFMConfig` | `dim` | `int` | required |
| `MFMConfig` | `kq` | `int` | required (`>= 0` in validator) |
| `MFMConfig` | `local_step_size` | `float` | required (`> 0` in validator) |
| `MFMConfig` | `tempering` | `ESSTemperingConfig` | default factory |
| `MFMConfig` | `enable_tempering` | `bool` | `True` |
| `MFMConfig` | `flow_net` | `VectorFieldNetConfig` | default factory |
| `MFMConfig` | `flow_train` | `FlowTrainingConfig` | default factory |
| `MFMConfig` | `cnf` | `CNFConfig` | default factory |
| `MFMConfig` | `global_kernel` | `GlobalFlowKernelConfig` | default factory |
| `MFMConfig` | `checkpoint_dir` | `str | None` | `None` |
| `MFMConfig` | `checkpoint_every` | `int` | `0` (disabled) |

## Nested config types

### `ESSTemperingConfig`

- `ess_frac: float = 0.95`
- `max_bisect_iter: int = 50`
- `tol: float = 1e-6`

### `VectorFieldNetConfig`

- `fourier_dim: int = 128`
- `fourier_std: float = 1.0`
- `hidden_x: tuple[int, ...] = (128, 128)`
- `hidden_t: tuple[int, ...] = (128, 128)`
- `hidden_xt: tuple[int, ...] = (128, 128)`
- `nonlinearity: str = "relu"`
- `grad_clip: float | None = None`

### `FlowTrainingConfig`

- `learning_rate: float = 1e-3`
- `weight_decay: float = 1e-4`
- `gradient_clip: float = 1.0`
- `sigma_min: float = 1e-4`

### `CNFConfig`

- `num_time_steps: int = 2`
- `rtol: float = 1e-5`
- `atol: float = 1e-5`
- `mxstep: int = 1000`
- `trace_estimator: Literal["hutchinson", "exact"] = "hutchinson"`
- `hutchinson_samples: int = 1`

### `GlobalFlowKernelConfig`

- `kind: Literal["rwmh", "imh"] = "rwmh"`
- `step_scale: float | None = None`

## Validation behavior

`run_mfm` performs explicit runtime validation and raises `ValueError` for invalid ranges.
See `flowmh/sampler/mfm_sampler.py::_validate_cfg`.

## CLI config schema

CLI config validation is defined in `flowmh/artifacts/schemas.py`.

### `CLIRunConfig`

| Field | Type | Constraint |
| --- | --- | --- |
| `seed` | `int` | `>= 0` |
| `output_dir` | `str` | non-empty |
| `target` | `TargetConfig` | required |
| `mfm` | `MFMCLIConfig` | required |

### `TargetConfig`

| Field | Type | Constraint |
| --- | --- | --- |
| `kind` | `Literal["std_normal", "mixture_4"]` | required |
| `dim` | `int | None` | required for `std_normal`; optional/`2` for `mixture_4` |

### `MFMCLIConfig`

| Field | Type | Constraint |
| --- | --- | --- |
| `n_steps` | `int` | `>= 1` |
| `n_chains` | `int` | `>= 1` |
| `kq` | `int` | `>= 0` |
| `local_step_size` | `float` | `> 0` |
| `enable_tempering` | `bool` | default `True` |
| `ess_frac` | `float` | `(0, 1]` |
| `max_bisect_iter` | `int` | `>= 1` |
| `global_kernel_kind` | `Literal["rwmh", "imh"]` | default `"rwmh"` |
| `checkpoint_every` | `int` | `>= 0` |
