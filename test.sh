#!/usr/bin/env bash
# ./test.sh <evaluation experiment> [Hydra overrides...]
# The experiment selects val/test, the checkpoint and the output directory.
set -euo pipefail
cd "$(dirname "$0")"
config=${1:?Usage: ./test.sh <experiment> [overrides...]}
shift
DEBUG=false python -m src.main "+experiment=$config" "$@"
