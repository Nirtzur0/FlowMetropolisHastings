# Installation

## Prerequisites

- Python `3.11+` (from `pyproject.toml` `requires-python`).
- A working `pip` installation.

## Install the library

```bash
python3 -m pip install -U pip
python3 -m pip install -e .
```

Command source: `README.md`.

## Install development dependencies

```bash
python3 -m pip install -e ".[dev]"
```

Command source: `README.md`, `.github/workflows/ci.yml`.

## Verify the environment

```bash
ruff check .
ruff format --check .
pyright
pytest
```

Command source: `.github/workflows/ci.yml`, `README.md`.

## Platform notes

- JAX CPU install works through the default dependency set.
- GPU/accelerator installs are platform-specific and are not pinned in this repository.

## Common installation issues

- If `pyright` is missing, install dev extras (`-e ".[dev]"`).
- If `pytest` import paths fail, run from repository root and keep default pytest import mode (`pyproject.toml`).
