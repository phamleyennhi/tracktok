#!/usr/bin/env bash
# Five conditioning frames, no guidance, 50k Kinetics-600 validation clips at 64x64.
# CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_frame_prediction.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIGS=${CONFIGS:-"32_dim128_multi_query_K32 128_dim128_multi_query_K32 256_dim64_multi_query_K16"}
for c in $CONFIGS; do
    ./test.sh "evaluation/denoiser_fp/vae_16x128x128/ae_vjepa2_1_pe_shared_identity_${c}_lightningdit_xl_fp" "$@"
done
