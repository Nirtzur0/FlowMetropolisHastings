# Data Model

Library-first MVP has no database. The “data model” is the in-memory and artifact schema for run outputs.

## Run Artifacts (Filesystem)

Default output layout (configurable):

- `artifacts/<run_id>/config.json`
- `artifacts/<run_id>/metrics.jsonl`
- `artifacts/<run_id>/samples.npz` (or chunked)
- `artifacts/<run_id>/checkpoint_<step>.npz`

## Invariants

- `config.json` must round-trip (load -> validate -> dump) without loss.
- `metrics.jsonl` lines must validate against a metrics schema.
- Samples must store:
  - chain dimension
  - step indices
  - transform metadata if constrained spaces are used

