# Conventions (Enforced)

## Repository Layout (Target State)

```text
flowmh/                 # production package (name TBD)
tests/                  # pytest
examples/               # small runnable scripts (non-test)
docs/                   # this docs system
```

## Tests (Enforced)

### Layout

```text
tests/
  unit/
  integration/
  e2e/
  helpers/
```

### Naming

- pytest file: `test_<behavior>.py`
- pytest function: `test_<unit_of_behavior>__<condition>__<expected>()`
- Markers/tags: `snake_case` (e.g. `unit`, `integration`, `e2e`, `slow`)

### Helper Imports

- Shared helpers live under `tests/helpers/`.
- Tests should import helpers via absolute imports:
  - `from tests.helpers.assertions import ...`
  - `from tests.helpers.factories import ...`
- `tests/conftest.py` may adjust `sys.path` minimally to keep helper imports working across pytest import modes.

## Naming

- Directories: `snake_case`
- Python modules/files: `snake_case.py`
- Classes/types: `PascalCase`
- Functions/variables: `snake_case`
- Constants: `UPPER_SNAKE_CASE`

## Typing

- Public functions/methods must be typed.
- Use Pyright as the typechecker.
- Minimize `Any`. Prefer `Protocol`, typed containers, and narrow unions.

## Formatting/Linting

- Ruff for lint + formatting.
- No silent numerical overflow in acceptance logic: MH decisions must be performed in log space.
