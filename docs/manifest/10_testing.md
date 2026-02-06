# Testing

## Test Runner

- Runner: `pytest`
- Python: `python3` (repo declares `>=3.11`; local runs observed on 3.12)

## Important Environment Note (Hermetic Runs)

Some developer machines may have globally installed pytest plugins that break this repo's test startup.
Always run tests with:

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`

Canonical entrypoint:

- `scripts/test.sh` (exports `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and runs `python3 -m pytest`)

## Marker Taxonomy

Markers are defined in `pytest.ini`:

- `unit`: fast, deterministic unit tests
- `integration`: cross-module and filesystem boundary tests (tmp_path only)
- `e2e`: end-to-end tests (subprocess/CLI)
- `slow`: longer-running or statistical sanity tests
- `optional_dep`: tests requiring optional third-party dependencies

## Test Command Map

- unit:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m unit -q`
- unit data contracts:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q tests/unit/data_contracts`
- integration:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m integration -q`
  - without slow integration tests:
    - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m "integration and not slow" -q`
- e2e:
  - `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -m e2e -q`
- all:
  - `scripts/test.sh -q`

## Environment Needs

- Unit: CPU only, no network, no filesystem writes (beyond pytest internals)
- Integration: CPU only; filesystem writes allowed only via `tmp_path`
- E2E: CPU only; requires ability to spawn subprocesses (`python3 -m diffmcmc.cli`)

