#!/bin/bash
# Build the TorchScript file (.pt) of every seed optimizer. Works from any directory; arguments are passed on.
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "${BASH_SOURCE[0]}")/scripts/build_seed_optimizers.py" "$@"
