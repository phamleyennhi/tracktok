#!/usr/bin/env bash
# bash scripts/compute_latent_statistics.sh <tokenizer config stem> [checkpoint]
# DATASET=ucf101 or DATASET=k600 selects one training dataset. OUT overrides the output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: compute_latent_statistics.sh <cfg> [checkpoint]}
experiment=autoencoder/vae_16x128x128/$name
checkpoint=${2:-checkpoints/autoencoder/ucf101_k600/$name.ckpt}
if [[ -n ${2:-} ]]; then
    OUT=${OUT:-$(dirname "$(dirname "$checkpoint")")/latent_statistics}
fi
case "${DATASET:-both}" in
    both) datasets=(ucf101 k600) ;;
    ucf101|k600) datasets=("$DATASET") ;;
    *) echo "Use DATASET=ucf101, k600 or both" >&2; exit 2 ;;
esac
for ds in "${datasets[@]}"; do
    if [[ "$ds" == ucf101 ]]; then
        config=compute_latent_statistics
        folder=ucf101
    else
        config=compute_latent_statistics_k600
        folder=kinetics_600
    fi
    output=${OUT:-metadata/latent_statistics/$folder}/${name}_${ds}.npz
    DEBUG=false python -m src.scripts.compute_latent_statistics --config-name "$config" \
        "autoencoder.experiment=$experiment" "autoencoder.checkpoint='$checkpoint'" "output_path='$output'"
done
