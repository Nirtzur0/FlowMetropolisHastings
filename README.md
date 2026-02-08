# FlowMH

JAX-first **Markovian Flow Matching (MFM)** sampling library for robust MCMC on hard, unnormalized targets.

FlowMH is for applied inference work and research prototypes where you want a **testable**, **reproducible** sampler that mixes local MCMC moves with a **flow-informed global MH** step trained on-the-fly.

**Quick links:** [Docs index](./docs/INDEX.md) · [Overview](./docs/manifest/00_overview.md) · [Architecture](./docs/manifest/01_architecture.md) · [Testing](./docs/manifest/10_testing.md) · [CI](./.github/workflows/ci.yml) · [Paper (PDF)](./NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf)

## What’s in the box

- **MALA** (batched) for vector-valued targets: `flowmh.run_mala`
- **MFM core loop**: ESS tempering + local MALA steps + flow-informed global MH steps: `flowmh.run_mfm`
- **Continuous normalizing flow (CNF)** components used by the global kernel (`flowmh/flow/`)
- **Checkpoint/resume** for long runs (pickle-based; intended for local use/tests)
- Basic targets and utilities for testing/sanity checks (`flowmh/targets/`)

## Status

This is an early, library-first MVP with a strong test/CI posture. The design docs are treated as source-of-truth for module boundaries and contracts. See `./docs/implementation/00_status.md` for the always-current execution snapshot.

## Quickstart 🚀

### Prerequisites

- Python **3.11+** (required by `pyproject.toml`)
- JAX runtime (CPU install works out of the box via pip; accelerator installs are platform-specific)

### Install

```bash
python3 -m pip install -U pip
python3 -m pip install -e .
```

For local development (lint/typecheck/tests):

```bash
python3 -m pip install -e ".[dev]"
```

### Run (minimal)

#### 1) MALA on a standard normal

```python
import jax
import jax.numpy as jnp

from flowmh import MALAConfig, RunConfig, run_mala


def log_prob(batch: jax.Array) -> jax.Array:
    # batch: [n, dim] -> [n]
    return -0.5 * jnp.sum(batch * batch, axis=-1)


cfg = RunConfig(n_steps=1_000, n_chains=64, mala=MALAConfig(step_size=0.1))
key = jax.random.PRNGKey(0)
key, key_init = jax.random.split(key)

init = jax.random.normal(key_init, shape=(cfg.n_chains, 2))
out = run_mala(key=key, init_positions=init, log_prob_fn=log_prob, cfg=cfg)

print(out.samples.shape)         # (n_steps, n_chains, dim)
print(float(out.acceptance_rate))
```

#### 2) MFM core loop on a standard normal

```python
import jax
import jax.numpy as jnp

from flowmh import MFMConfig, run_mfm
from flowmh.config import ESSTemperingConfig


def log_prob(x: jax.Array) -> jax.Array:
    # x: [dim] -> scalar
    return -0.5 * jnp.dot(x, x)


cfg = MFMConfig(
    n_steps=200,
    n_chains=32,
    dim=2,
    kq=9,  # run one global step every (kq+1) iterations
    local_step_size=0.1,
    enable_tempering=True,
    tempering=ESSTemperingConfig(ess_frac=0.9),
    checkpoint_dir=None,
    checkpoint_every=0,
)

out = run_mfm(key=jax.random.PRNGKey(0), target_log_prob=log_prob, cfg=cfg)

print(out.samples.shape)  # (n_steps, n_chains, dim)
print(out.betas.shape)    # (n_steps,)
```

## Usage

### Public API

The top-level package exports the primary entry points:

- `flowmh.run_mala`, `flowmh.MALAConfig`, `flowmh.RunConfig`, `flowmh.MALAResult`
- `flowmh.run_mfm`, `flowmh.MFMConfig`, `flowmh.MFMResult`
- `flowmh.Target` (protocol for target distributions)

See `./docs/manifest/04_api_contracts.md` for the contract-level view.

### Checkpointing and resume (MFM)

`run_mfm` can write checkpoints when `cfg.checkpoint_dir` is set and `cfg.checkpoint_every > 0`.
Checkpoints are stored as pickle files named like `mfm_step_000100.pkl` under that directory.

> [!WARNING]
> Pickle is not safe to load from untrusted sources. This project’s checkpointing helper is intended for local use and tests.

Example:

```python
import jax
import jax.numpy as jnp

from flowmh import MFMConfig, run_mfm


def log_prob(x: jax.Array) -> jax.Array:
    return -0.5 * jnp.dot(x, x)


cfg = MFMConfig(
    n_steps=300,
    n_chains=32,
    dim=2,
    kq=9,
    local_step_size=0.1,
    checkpoint_dir="./checkpoints",
    checkpoint_every=50,
)

# Start a run (writes checkpoints every 50 steps)
_ = run_mfm(key=jax.random.PRNGKey(0), target_log_prob=log_prob, cfg=cfg)

# Resume from a checkpoint file path
out2 = run_mfm(
    key=jax.random.PRNGKey(1),
    target_log_prob=log_prob,
    cfg=cfg,
    resume_from="./checkpoints/mfm_step_000100.pkl",
)
```

## Development

Commands below are exactly what CI runs (`./.github/workflows/ci.yml`):

```bash
python3 -m pip install -e ".[dev]"

ruff check .
ruff format --check .
pyright
pytest
```

### Test selection

The test suite uses pytest markers (declared in `pyproject.toml`):

```bash
pytest -m "unit and not slow"
pytest -m integration
pytest -m e2e
pytest -m "not slow"
```

### Pre-commit (optional)

```bash
python3 -m pip install -e ".[dev]"
pre-commit install
```

## Repo docs model 📚

Docs are intentionally split into two layers:

- `./docs/manifest/`: stable “what/why” (architecture, decisions, contracts)
- `./docs/implementation/`: execution tracking (status, checklists, worklog)

One notable convention: CI enforces **docs guardrails** when production code or tests change (see `./scripts/ci_guardrails.py` and `./docs/manifest/11_ci.md`).

<details>
<summary><strong>Project structure (high level)</strong></summary>

```text
flowmh/        # library code (samplers, kernels, flow, targets, diagnostics, checkpointing)
tests/         # unit/integration/e2e suites (marker-driven)
docs/          # manifest (stable) + implementation (tracking)
scripts/       # CI guardrails
```

</details>

## TODO (repo hygiene)

- Add an explicit `./LICENSE` file (the package metadata declares MIT, but the license text file is not present).
- Add `CONTRIBUTING.md` with dev workflow + expectations (CI guardrails, test markers, formatting/typechecking).
- Add one runnable example script under `./scripts/` or `./docs/` that demonstrates MFM on a multimodal toy target (library already contains `flowmh.targets.mixture.make_4_mode_mixture`).

## Acknowledgments / References

- Cabezas, Sharrock, Nemeth (NeurIPS 2024), “Markovian Flow Matching: Accelerating MCMC with Continuous Normalizing Flows”. See the included PDF: `./NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf`.

## License

MIT is declared in `pyproject.toml`, but a `LICENSE` file is currently missing. See TODO above.
