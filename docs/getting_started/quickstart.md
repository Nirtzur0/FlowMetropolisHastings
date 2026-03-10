# Quickstart

This is the shortest path from install to a verified run.

## 1) Install

```bash
python3 -m pip install -e .
```

## 2) Run a minimal MALA example

```python
import jax
import jax.numpy as jnp

from flowmh import MALAConfig, RunConfig, run_mala


def log_prob(batch: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(batch * batch, axis=-1)


cfg = RunConfig(n_steps=1000, n_chains=64, mala=MALAConfig(step_size=0.1))
key = jax.random.PRNGKey(0)
key, key_init = jax.random.split(key)
init = jax.random.normal(key_init, shape=(cfg.n_chains, 2))
out = run_mala(key=key, init_positions=init, log_prob_fn=log_prob, cfg=cfg)

print(out.samples.shape)
print(float(out.acceptance_rate))
```

Snippet source: `README.md`.

## 3) Verify core quality gates

```bash
pyright
pytest -q
```

## 4) Optional: run via CLI and export artifacts

```bash
flowmh run --config path/to/config.json
```

See `docs/reference/cli.md` for the JSON config schema.

## 5) Interpret outputs quickly

- `out.samples`: sample tensor (`n_steps`, `n_chains`, `dim`).
- `out.acceptance_rate`: mean acceptance ratio.

See `docs/how_to/interpret_outputs.md` for full guidance.
