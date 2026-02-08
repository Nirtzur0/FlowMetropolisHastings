# Security

## Threat Model (MVP)

This is a local library. Primary risks are:

- accidental leakage of secrets in logs (e.g., W&B keys)
- unsafe execution of untrusted target code (user-provided `log_prob`)

## Baselines

- Do not log environment variables by default.
- Optional integrations (W&B, Sentry) must be opt-in via config/env.
- If an API/server is introduced later, add:
  - authn/authz
  - rate limiting
  - request validation
  - secrets management via env + a secret store

