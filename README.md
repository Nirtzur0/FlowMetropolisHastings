# FlowMH

JAX-first **Markovian Flow Matching (MFM)** research library for studying local/global MCMC on unnormalized targets.

FlowMH currently positions itself as a **testable**, **reproducible** sampler scaffold with local MALA moves, a flow-informed global MH step, paper-derived benchmark targets, and strong contract coverage. Its hard-target performance story is still under active audit and should be treated as a benchmark-in-progress rather than an established result.

**Quick links:** [Docs index](./docs/INDEX.md) · [Overview](./docs/manifest/00_overview.md) · [Architecture](./docs/manifest/01_architecture.md) · [Testing](./docs/manifest/10_testing.md) · [Research audit](./docs/implementation/reports/repo_audit.md) · [Literature review](./docs/manifest/20_literature_review.md) · [CI](./.github/workflows/ci.yml) · [Contributing](./CONTRIBUTING.md) · [Changelog](./CHANGELOG.md) · [Paper (PDF)](./NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf)

## What’s in the box

- **MALA** (batched) for vector-valued targets: `flowmh.run_mala`
- **MFM core loop**: ESS tempering + local MALA steps + flow-informed global MH steps: `flowmh.run_mfm`
- **Continuous normalizing flow (CNF)** components used by the global kernel (`flowmh/flow/`)
- **Checkpoint/resume** for long runs (pickle-based; intended for local use/tests)
- Basic targets and utilities for testing/sanity checks (`flowmh/targets/`)

## Status

This is an early, library-first MVP with a strong test/CI posture. The design docs are treated as source-of-truth for module boundaries and contracts. See `./docs/implementation/00_status.md` for the always-current execution snapshot.

Current research status:
- sampler math and contract coverage are in good shape
- paper-derived benchmark targets are now internalized
- current reproduced benchmark evidence does **not** yet justify broad claims of superior hard-target performance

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

#### 3) CLI run with artifact export

Create a run config JSON (schema in `docs/reference/cli.md`), then run:

```bash
flowmh run --config path/to/config.json
```

This writes:
- `config.json`
- `metrics.jsonl`
- `samples.npz`

## Usage

### Public API

The top-level package exports the primary entry points:

- `flowmh.run_mala`, `flowmh.MALAConfig`, `flowmh.RunConfig`, `flowmh.MALAResult`
- `flowmh.run_mfm`, `flowmh.MFMConfig`, `flowmh.MFMResult`
- `flowmh.Target` (protocol for target distributions)

See `./docs/manifest/04_api_contracts.md` for the contract-level view.

### CLI

FlowMH also provides a CLI entrypoint:

```bash
flowmh run --config path/to/config.json
```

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

### Contributor quickstart

Run this sequence from a clean checkout:

```bash
python3 -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Smoke-run the canonical contributor example:

```bash
python3 scripts/run_mfm_mixture_example.py
```

Run the paper-derived benchmark harness:

```bash
python3 scripts/run_paper_benchmarks.py --benchmark mixture_4 --n-steps 128 --n-chains 128 --kq 99 --local-step-size 0.2 --trace-estimator exact
```

Then read:
- `./CONTRIBUTING.md` for contribution workflow and docs update requirements.
- `./docs/manifest/09_runbook.md` for command map details.
- `./docs/troubleshooting.md` for known local environment failures.
- `./docs/implementation/00_status.md` and `./docs/implementation/03_worklog.md` for current execution context.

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
scripts/       # CI guardrails + runnable examples
```

</details>

## Contributing

Use `./CONTRIBUTING.md` as the canonical contributor workflow.
For every PR, run the quality gates, run the example script, and keep implementation tracking docs synchronized.

## Acknowledgments / References

- Cabezas, Sharrock, Nemeth (NeurIPS 2024), “Markovian Flow Matching: Accelerating MCMC with Continuous Normalizing Flows”. See the included PDF: `./NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf`.

## License

MIT. See `./LICENSE`.
