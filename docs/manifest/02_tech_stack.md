# Tech Stack

FlowMH is a library-first sampling project. This page describes the stack that is implemented now and the stack that is explicitly deferred.

## Implemented Stack (Current)

- Runtime: Python `3.11+` (`pyproject.toml`)
- Numerical backend: JAX
- Model/training: Flax + Optax
- ODE integration: `jax.experimental.ode.odeint` (`flowmh/flow/cnf.py`)
- Configuration:
  - `pydantic` models for local sampler config (`RunConfig`, `MALAConfig`)
  - dataclass-based configs for MFM internals (`MFMConfig` and nested structs)
- CLI:
  - `flowmh run --config ...` command (`flowmh/cli.py`)
  - console script entrypoint via `pyproject.toml`
- Persistence: pickle checkpoint files (`flowmh/checkpointing/pickle_ckpt.py`)
- Artifact export pipeline:
  - schema-validated `config.json`, `metrics.jsonl`, `samples.npz` (`flowmh/artifacts/*`)
- Testing: pytest with marker-based suites (`unit`, `integration`, `e2e`, `slow`)
- Lint/format: Ruff
- Typecheck: Pyright
- CI: GitHub Actions (`.github/workflows/ci.yml`)

## Deferred / Planned Stack (Not Yet Implemented)

- Structured runtime logging sinks and tracing integration
- Diffrax-based ODE backend option

These are tracked in milestone/checklist docs and should not be treated as currently shipped runtime surfaces.

## Option B (Future Scale-Out)

If project scope expands from library to service/orchestrated runtime, candidate additions are:

- FastAPI for job submission/status
- Postgres for run metadata
- Queue layer (Redis + worker)
- Object storage for artifacts
- OpenTelemetry/Prometheus for telemetry

This is not part of the current repository runtime.
