# Runbook

## Local Development Commands (Planned)

Once scaffolding exists:

```bash
python3 -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pyright
pytest -q
```

## Environment Variables (Planned)

- `FLOWMH_ARTIFACT_DIR`: where to write artifacts (default: `./artifacts`)
- `WANDB_DISABLED`: disable W&B integration explicitly
- `WANDB_API_KEY`: only needed if W&B callback enabled

## Common Workflows

- Run a local example (2D mixture) from CLI.
- Resume from checkpoint.
- Export diagnostics as JSON/CSV.

## Library Usage (Current)

MALA:

```python
import jax
import jax.numpy as jnp

from flowmh.config import MALAConfig, RunConfig
from flowmh.sampler import run_mala

def log_prob(batch: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(batch * batch, axis=-1)

cfg = RunConfig(n_steps=1_000, n_chains=64, mala=MALAConfig(step_size=0.1))
key = jax.random.PRNGKey(0)
init = jnp.zeros((cfg.n_chains, 2))
out = run_mala(key, init, log_prob, cfg)
```

MFM (core loop):

```python
import jax
import jax.numpy as jnp

from flowmh.config import ESSTemperingConfig, MFMConfig
from flowmh.sampler import run_mfm

def log_prob(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.dot(x, x)

cfg = MFMConfig(
    n_steps=200,
    n_chains=32,
    dim=2,
    kq=9,
    local_step_size=0.1,
    enable_tempering=True,
    tempering=ESSTemperingConfig(ess_frac=0.9),
    checkpoint_dir=None,
    checkpoint_every=0,
)

out = run_mfm(key=jax.random.PRNGKey(0), target_log_prob=log_prob, cfg=cfg)
```
