#!/usr/bin/env bash
# UCF-101 class-conditional gFVD, 10k samples, 50 Euler steps and CFG 3.0.
# CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_generation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIGS=${CONFIGS:-"32_dim128_multi_query_K32 64_dim128_multi_query_K32 128_dim128_multi_query_K32 256_dim64_multi_query_K16 512_dim32_multi_query_K8 1024_dim16_multi_query_K4"}
for c in $CONFIGS; do
    ./test.sh "evaluation/denoiser/vae_16x128x128/ae_vjepa2_1_pe_shared_identity_${c}_lightningdit_xl" "$@"
done
