# API Contracts

This project is a library; “API” means stable Python contracts at module boundaries.

## Target Contract

`Target` is the key boundary between user code and the sampler.

Minimum required:

- `log_prob(x) -> float`

Recommended:

- `grad_log_prob(x) -> x-like` (optional; otherwise autodiff)
- `transform`: optional constrained/unconstrained mapping and Jacobian corrections
- `init_sample(key, n_chains) -> batch` (optional)

### Error handling

- `log_prob` must return finite values for typical samples; if not, `Sampler` must either fail fast or apply a configured recovery policy (see `docs/manifest/01_architecture.md`).

## Sampler Contract (MFM)

The sampler produces:

- samples (raw chain states or post-warmup samples)
- diagnostics (KSD/MMD/ESS, acceptance rates, timings)
- trained flow parameters (optional output)
- checkpoints (optional)

## Config Contract

All configs must:

- validate at construction time (Pydantic v2)
- be serializable (JSON-friendly)
- include defaults and explicit versioning

