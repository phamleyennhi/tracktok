#!/bin/bash
# Token impact visualization (paper Sec. 4.1, Fig. 9).
#
# Per-sample token impact: encode a clip once, re-decode with one token zeroed at a time, assign
#     each pixel to the token whose removal changes it most, and colour tokens by the top-3 PCA
#     components of their latents. 100 UCF-101 clips (one per action class, seed 42).
#
#   bash scripts/token_impact.sh                 # TrackTok with 32, 128 and 256 tokens
#   BUDGETS=128 bash scripts/token_impact.sh
#   BUDGETS=128 bash scripts/token_impact.sh \    # your own tokenizer (same architecture)
#       checkpointing.load=outputs/autoencoder/vae_16x128x128/<cfg>/<run_id>/checkpoints/last.ckpt \
#       hydra.run.dir=outputs/token_vis/my_run
#   (extra arguments are Hydra overrides and win over the ones set here)
#
#   Output: outputs/token_vis/per_token_visualization/vae_16x128x128/<config>/val/video_dataset/
#           per_token_visualization/per_token_vis/<video>/{original,reconstruction,latent_pca,
#           latent_pca_overlay}_frames/ (+ mp4s); then
#   python scripts/visualize_per_token_qualitative_grid.py --roots <that per_token_vis dir>
#   builds input / reconstruction / token-map rows per clip.
set -e
cd "$(dirname "$0")/.."
BUDGETS=${BUDGETS:-"32 128 256"}
for n in $BUDGETS; do
    case $n in
        32)  cfg=ae_vjepa2_1_pe_shared_identity_32_dim128_multi_query_K32;  dim=128; q=1 ;;
        128) cfg=ae_vjepa2_1_pe_shared_identity_128_dim128_multi_query_K32; dim=128; q=4 ;;
        256) cfg=ae_vjepa2_1_pe_shared_identity_256_dim64_multi_query_K16;  dim=64;  q=16 ;;
        *) echo "unknown budget $n (use 32, 128 or 256)"; exit 1 ;;
    esac
    ./test.sh token_vis/per_token_visualization \
        model_wrapper.autoencoder.bottleneck_token_num=$n \
        model_wrapper.autoencoder.bottleneck_dim=$dim \
        model_wrapper.autoencoder.queries_per_cluster=$q \
        checkpointing.load=checkpoints/autoencoder/ucf101_k600/${cfg}.ckpt \
        hydra.run.dir=outputs/token_vis/per_token_visualization/vae_16x128x128/${cfg} "$@"
done
