#!/usr/bin/env bash
# ./train.sh <experiment> [run_id] [Hydra overrides...]
# Reusing a run ID resumes from outputs/<experiment>/<run_id>/checkpoints/last.ckpt.
set -euo pipefail
cd "$(dirname "$0")"
config=${1:?Usage: ./train.sh <experiment> [run_id] [overrides...]}
shift
if (( $# )) && [[ "$1" != *=* && "$1" != [~-]* ]]; then
    id=$1
    shift
else
    id=$(date '+%Y-%m-%d_%H-%M-%S')
fi
DEBUG=false python -m src.main "+experiment=$config" \
    "hydra.run.dir=./outputs/$config/$id" hydra.job.name=train mode=train "$@"
