#!/usr/bin/env bash
# UCF-101 rFVD, PSNR, SSIM, LPIPS and MSE. The original runs used train for both.
# SPLIT=mixed uses val for pixel/perceptual metrics and train for rFVD.
# SPLIT=val uses val for both, as described in Appendix A.1.
# CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_reconstruction.sh
set -euo pipefail
cd "$(dirname "$0")/.."
case "${SPLIT:-train}" in
    train) image_split=train; fvd_split=train; output=autoencoder ;;
    mixed) image_split=val; fvd_split=train; output=autoencoder_mixed ;;
    val)   image_split=val; fvd_split=val; output=autoencoder_val ;;
    *) echo "Use SPLIT=train, mixed or val" >&2; exit 2 ;;
esac
CONFIGS=${CONFIGS:-"32_dim128_multi_query_K32 64_dim128_multi_query_K32 128_dim128_multi_query_K32 256_dim64_multi_query_K16 512_dim32_multi_query_K8 1024_dim16_multi_query_K4"}
for c in $CONFIGS; do
    tok=ae_vjepa2_1_pe_shared_identity_${c}
    ./test.sh "evaluation/autoencoder/vae_16x128x128/$tok" \
        "data_wrapper.validations.reconstruction.dataset_split=$image_split" \
        "data_wrapper.validations.reconstruction_train_fvd.dataset_split=$fvd_split" \
        "hydra.run.dir=outputs/evaluation/$output/vae_16x128x128/$tok" "$@"
done
