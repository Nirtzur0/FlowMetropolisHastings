# Tech Stack

The default stack in the prompt template is oriented to service-backed apps. This project is **library-first** (MCMC + CNF sampling). We still adopt the same rigor: typed boundaries, CI gating, observability, and reproducible execution.

## Option A: Simplest Robust (Recommended)

- Runtime: Python 3.11+
- Numerical backend: JAX
- NN: Flax (model definition), Optax (optimizers)
- ODE: Diffrax (preferred); fallback to `jax.experimental.ode.odeint` for minimal installs
- Config + validation: Pydantic v2 + pydantic-settings
- CLI: Typer (thin wrapper around library APIs)
- Logging: stdlib logging + JSON formatter (or structlog)
- Testing: pytest
- Lint/format: Ruff (incl. formatter)
- Typecheck: Pyright (strict at boundaries)
- CI: GitHub Actions

## Option B: More Scalable/Advanced

Everything in Option A, plus:

- Orchestrated experiment runner:
  - FastAPI for job submission and artifact browsing
  - Postgres for run metadata
  - Redis + RQ/Arq for background jobs
  - S3-compatible object store for artifacts
  - OpenTelemetry + Prometheus metrics

This is useful for teams running many long jobs, but it is not needed to make the algorithm useful.

