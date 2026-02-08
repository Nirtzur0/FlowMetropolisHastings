# Observability

## Logging

- Structured JSON logs (default).
- Always include: `run_id`, `step`, `beta`, acceptance metrics, loss, timings.
- Provide a callback interface for integrations (W&B, TensorBoard, custom dashboards).

## Metrics

Track at minimum:

- local acceptance rate
- global acceptance rate
- flow loss
- ESS-tempering `beta` progression
- wall-clock timings (per step and aggregate)
- basic sample diagnostics (ESS, autocorr) when feasible

## Tracing

OpenTelemetry is optional in MVP. If added, it must not be a hard dependency.

