#!/usr/bin/env bash
set -euo pipefail

# Some developer machines have incompatible third-party pytest plugins installed globally.
# Disabling auto-load keeps this repo's tests hermetic.
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

exec python3 -m pytest "$@"

