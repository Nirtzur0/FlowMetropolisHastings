# Checklist: Milestones (Deliverable 5)

## Milestone 0: Scaffolding + CI

- [x] Create Python package skeleton + tooling (`ruff`, `pyright`, `pytest`, `pre-commit`).
  - AC: `ruff`, `pyright`, `pytest` run locally; CI mirrors local commands.
  - Verify: `python3 -m pip install -e ".[dev]"`, `ruff check .`, `ruff format --check .`, `pyright`, `pytest -q`
  - Files: `pyproject.toml`, `README.md`, `.gitignore`, `flowmh/__init__.py`, `flowmh/config.py`, `.github/workflows/ci.yml`, `tests/test_mala_gaussian.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: black+isort+flake8 vs ruff; mypy vs pyright

## Milestone 1: MVP Sampler (Toy Targets)

- [x] Implement `Target` contract and minimal MALA local kernel.
  - AC: Samples from standard normal match mean/var within tolerance.
  - Verify: `pytest -q`
  - Files: `flowmh/targets/protocols.py`, `flowmh/kernels/mala.py`, `flowmh/sampler/mala_sampler.py`, `tests/test_mala_gaussian.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: BlackJAX direct dependency vs internal minimal kernel (built minimal internal kernel)

- [x] Implement flow model + FM loss + global kernel (RWMH/IMH in reference space).
  - AC: `run_mfm(...)` runs end-to-end and produces finite samples/losses; global step is log-space MH; supports `rwmh` and `imh`.
  - Verify: `pytest -q` (see `tests/test_mfm_gaussian.py`)
  - Files: `flowmh/flow/cnf.py`, `flowmh/flow/training.py`, `flowmh/flow/vector_field_net.py`, `flowmh/kernels/global_flow.py`, `flowmh/sampler/mfm_sampler.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: Diffrax vs odeint (chose `odeint` for MVP; Diffrax remains an option)

- [x] Implement ESS-based tempering (beta schedule).
  - AC: `beta` monotonically increases to 1 when possible; bisection targets `ess_frac` within tolerance.
  - Verify: `pytest -q` (see `tests/test_tempering_ess.py`)
  - Files: `flowmh/tempering/ess.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: fixed ladder vs ESS-based (implemented ESS-based)

## Milestone 2: Hardening

- [x] Checkpoint/resume with deterministic equivalence tests.
  - AC: resume reproduces the same samples/metrics given fixed seeds.
  - Verify: `pytest -q` (see `tests/test_mfm_checkpoint_resume.py`)
  - Files: `flowmh/checkpointing/pickle_ckpt.py`, `flowmh/sampler/mfm_sampler.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: NPZ/msgpack/orbax (used pickle for MVP with explicit safety note)

- [x] Constrained transform: positive reals (Softplus) + change-of-variables wrapper.
  - AC: softplus round-trip works; change-of-variables log-prob matches manual derivation.
  - Verify: `pytest -q` (see `tests/test_transforms_softplus.py`)
  - Files: `flowmh/transforms/softplus.py`, `flowmh/targets/transformed.py`, `tests/test_transforms_softplus.py`
  - Docs: `docs/implementation/00_status.md`, `docs/implementation/03_worklog.md`
  - Alternatives: distrax bijectors vs custom minimal (implemented minimal)

- [ ] Constrained transform: simplex (stick-breaking) + tests.
  - AC: stick-breaking round-trip works; Jacobian is correct; toy simplex target runs.
  - Verify: `pytest -q`
  - Files: `flowmh/transforms/*`, `tests/*`
  - Docs: `docs/manifest/04_api_contracts.md`
  - Alternatives: distrax bijectors vs custom minimal

## Milestone 3: Usability

- [ ] CLI with artifact writing and schema-validated outputs.
  - AC: `flowmh run --config ...` writes `config.json`, `metrics.jsonl`, `samples.*`.
  - Verify: `pytest -q` (CLI e2e tests)
  - Files: `flowmh/cli.py`, `flowmh/artifacts/*`
  - Docs: `docs/manifest/09_runbook.md`, `docs/manifest/05_data_model.md`
  - Alternatives: Typer vs Click vs argparse
