# Decisions

## 2026-02-06: Adopt pytest marker taxonomy + hermetic test entrypoint

- Decision: standardize on `pytest` markers: `unit`, `integration`, `e2e`, `slow`, `optional_dep`.
- Decision: require running tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` to avoid failures caused by globally installed third-party pytest plugins.
- Implementation:
  - markers declared in `pytest.ini`
  - canonical runner in `scripts/test.sh`

## 2026-02-06: Add first-class data contract tests

- Decision: treat range/completeness checks as contract tests under `tests/**/data_contracts/`.
- Decision: use shared assertion helpers with debug-first messages in `tests/helpers/assertions.py`.

