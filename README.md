<p align="center">
  <img src="./docs/assets/branding/flowmh-logo.svg" alt="FlowMH logo" width="172">
</p>

# FlowMH

JAX-first Markovian Flow Matching for people who want sampler code they can actually read.

FlowMH is a research-oriented library for studying the combination of local MCMC, flow-informed global proposals, and adaptive tempering on unnormalized targets. It is strongest today as a reproducible, well-tested sampler scaffold. Its hard-target performance story is still a benchmark-in-progress.

**Start here:** [Understanding FlowMH](./docs/explanation/understanding_flowmh.md) · [Docs Index](./docs/INDEX.md) · [Research Audit](./docs/implementation/reports/repo_audit.md) · [Literature Review](./docs/manifest/20_literature_review.md) · [NeurIPS 2024 paper PDF](./NeurIPS-2024-markovian-flow-matching-accelerating-mcmc-with-continuous-normalizing-flows-Paper-Conference.pdf)

> [!IMPORTANT]
> FlowMH currently presents itself conservatively: correctness-focused, benchmark-aware, and explicit about what is implemented versus what is only claimed by the paper.

## Why This Exists

Sampling from difficult unnormalized densities is awkward for two opposite reasons:

- purely local samplers can mix slowly across separated modes,
- purely learned global proposals can look clever right up until they break detailed balance or become expensive to trust.

FlowMH exists to make that tradeoff inspectable. It gives you a small JAX-first codebase where you can study:

- batched MALA for local movement,
- a CNF-backed global MH proposal,
- ESS-based tempering,
- artifact export and checkpoint/resume,
- paper-derived benchmark targets and diagnostics.

It is here to make research sampler code less mysterious and slightly less temperamental.

## What It Does

- Runs local MALA with a simple public API: `flowmh.run_mala`
- Runs the full MFM loop with local steps, flow training, and global MH moves: `flowmh.run_mfm`
- Exposes a CLI for config-driven runs and artifact export: `flowmh run --config ...`
- Includes internal benchmark targets for 4-mode, 16-mode, Allen-Cahn, and LGCP audit runs
- Ships with strong unit, integration, and e2e coverage around sampler math and contracts

## Quick Example

The shortest useful example is the full MFM loop on a standard normal target:

```python
import jax
import jax.numpy as jnp

from flowmh import MFMConfig, run_mfm
from flowmh.config import ESSTemperingConfig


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

out = run_mfm(
    key=jax.random.PRNGKey(0),
    target_log_prob=log_prob,
    cfg=cfg,
)

print(out.samples.shape)  # (n_steps, n_chains, dim)
print(out.betas.shape)    # (n_steps,)
```

If you want the bigger picture before touching code, read [Understanding FlowMH](./docs/explanation/understanding_flowmh.md).

## Installation

Python `3.11+` is required.

Install the library:

```bash
python3 -m pip install -U pip
python3 -m pip install -e .
```

Install development tooling as well:

```bash
python3 -m pip install -e ".[dev]"
```

## How To Run

### Library API

Run local MALA:

```python
import jax
import jax.numpy as jnp

from flowmh import MALAConfig, RunConfig, run_mala


def log_prob(batch: jax.Array) -> jax.Array:
    return -0.5 * jnp.sum(batch * batch, axis=-1)


cfg = RunConfig(n_steps=1_000, n_chains=64, mala=MALAConfig(step_size=0.1))
key = jax.random.PRNGKey(0)
key, key_init = jax.random.split(key)
init = jax.random.normal(key_init, shape=(cfg.n_chains, 2))

out = run_mala(key=key, init_positions=init, log_prob_fn=log_prob, cfg=cfg)
print(out.samples.shape)
print(float(out.acceptance_rate))
```

### CLI

Create a JSON config and run:

```bash
flowmh run --config path/to/config.json
```

Equivalent module invocation:

```bash
python3 -m flowmh.cli run --config path/to/config.json
```

Successful runs write:

- `config.json`
- `metrics.jsonl`
- `samples.npz`

See [CLI Reference](./docs/reference/cli.md) for the config shape.

### Contributor smoke path

Run the quality gates:

```bash
ruff check .
ruff format --check .
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

Run the example script:

```bash
python3 scripts/run_mfm_mixture_example.py
```

Run the paper-derived benchmark harness:

```bash
python3 scripts/run_paper_benchmarks.py --benchmark mixture_4 --n-steps 128 --n-chains 128 --kq 99 --local-step-size 0.2 --trace-estimator exact
```

What success looks like:

- library examples return sample tensors and acceptance diagnostics,
- CLI runs emit `config.json`, `metrics.jsonl`, and `samples.npz`,
- the contributor quality gates finish green.

## How It Works

FlowMH combines three ideas:

1. local MALA steps keep the chain honest and gradient-aware,
2. a continuously trained vector field defines a CNF that proposes bigger global moves,
3. ESS tempering changes the target gradually instead of demanding full difficulty up front.

The whole loop looks like this:

```mermaid
flowchart LR
    A["Target log density"] --> B["Annealed target pi_beta"]
    B --> C["Local MALA updates"]
    C --> D["Train vector field on current particles"]
    D --> E["CNF forward/inverse maps"]
    E --> F["Global MH proposal (RWMH or IMH in base space)"]
    F --> G["Accept or reject"]
    G --> H["Samples, betas, losses, artifacts"]
```

The longer explanation, math, and code map live in [Understanding FlowMH](./docs/explanation/understanding_flowmh.md).

## Common Workflows

### I want to understand the method before I run anything

Read:

- [Understanding FlowMH](./docs/explanation/understanding_flowmh.md)
- [Architecture](./docs/explanation/architecture.md)
- [Research Audit](./docs/implementation/reports/repo_audit.md)

### I want to run a small library example

Use:

- the MALA example above,
- the MFM example above,
- or `python3 scripts/run_mfm_mixture_example.py`

### I want a config-driven run with saved artifacts

Use:

- `flowmh run --config ...`
- then inspect [Interpret Outputs](./docs/how_to/interpret_outputs.md)

### I want to reproduce the repository's current evidence

Use:

- `python3 scripts/run_paper_benchmarks.py ...`
- [Research Audit](./docs/implementation/reports/repo_audit.md)
- [Literature Review](./docs/manifest/20_literature_review.md)

## Project Structure

```text
flowmh/
  sampler/         orchestration entrypoints for MALA and MFM
  kernels/         local and global MH transitions
  flow/            vector field, CNF mechanics, and flow matching loss
  tempering/       ESS-based annealing schedule
  targets/         toy and paper-derived targets
  diagnostics/     KSD, MMD, and benchmark helpers
  artifacts/       CLI run artifact schemas and IO
tests/             unit, integration, and e2e coverage
scripts/           runnable examples and benchmark harnesses
docs/              docs index, explanation pages, reference, and audits
```

## Troubleshooting And Docs Map

- New here: [Docs Index](./docs/INDEX.md)
- Install and first run: [Quickstart](./docs/getting_started/quickstart.md)
- CLI config details: [CLI Reference](./docs/reference/cli.md)
- Output interpretation: [Interpret Outputs](./docs/how_to/interpret_outputs.md)
- Known environment issues: [Troubleshooting](./docs/troubleshooting.md)
- Current engineering state: [Status](./docs/implementation/00_status.md) and [Worklog](./docs/implementation/03_worklog.md)

## State Of The Evidence

The current repo evidence supports these claims:

- the core sampler math is implemented and tested carefully,
- the library is useful as a research baseline and teaching scaffold,
- the benchmark harness and paper-derived targets are wired into the repo.

The current repo evidence does **not** yet support broad claims that FlowMH already outperforms local-only MALA on hard targets. The current benchmark verdict remains: promising method, conservative implementation posture, more empirical work needed.

## Contributing

Use [CONTRIBUTING.md](./CONTRIBUTING.md) as the canonical workflow.

If you are changing code, the expected baseline is:

```bash
ruff check .
ruff format --check .
pyright
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

## Citation And References

Primary context:

- Cabezas, Sharrock, Nemeth, *Markovian Flow Matching: Accelerating MCMC with Continuous Normalizing Flows* (NeurIPS 2024)
- [Research Audit](./docs/implementation/reports/repo_audit.md)
- [Literature Review](./docs/manifest/20_literature_review.md)

If you use this repository academically, cite the original MFM paper and describe FlowMH as a separate implementation unless you have reproduced paper-level results in your own setup.

## License

MIT. See [LICENSE](./LICENSE).
