# How-To: Configuration

Use this page to choose sampler settings that match your run goals.

## Core config objects

Defined in `flowmh/config.py`:

- `MALAConfig(step_size)`
- `RunConfig(n_steps, n_chains, mala)`
- `MFMConfig(...)` with nested:
  - `ESSTemperingConfig`
  - `VectorFieldNetConfig`
  - `FlowTrainingConfig`
  - `CNFConfig`
  - `GlobalFlowKernelConfig`

## Common configuration recipes

### Fast local sanity check

- `n_steps`: small (`<=200`)
- `n_chains`: small (`8-16`)
- `enable_tempering`: `False`

### More stable multimodal exploration

- `enable_tempering`: `True`
- `tempering.ess_frac`: around `0.9-0.95`
- `kq`: tune to balance local/global step frequency

### Long run with resume

- Set `checkpoint_dir` and `checkpoint_every > 0` in `MFMConfig`.

## Guardrails

- `step_size` and `local_step_size` must be positive.
- `n_steps`, `n_chains`, `dim` must be `>= 1`.
- Invalid values fail fast in sampler validation.

Evidence: `flowmh/sampler/mala_sampler.py`, `flowmh/sampler/mfm_sampler.py`.

## Configuration references

- Full field reference: `docs/reference/configuration.md`
- Data contracts for outputs: `docs/reference/data_formats.md`
- CLI schema details: `docs/reference/cli.md` (`flowmh run --config ...`)
