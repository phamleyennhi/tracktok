#!/bin/bash
# Unsupervised object discovery + tracking on YouTube-VIS 2021 (paper Sec. 4.3, Fig. 7, App. B):
# token purity, per-frame FG-ARI / mBO, and whole-video FG-ARI / mBO / J&F on the 210 held-out
# videos at 518 px, with the linking + merge configuration selected on the training split
# (Tab. B1), for the TrackTok YTVIS tokenizer (28 tokens / dim 64, 4-frame clips).
#
#   bash scripts/token_tracking_val.sh
#   CKPT=outputs/<experiment>/<run_id>/checkpoints/last.ckpt OUT=outputs/evaluation/token_tracking/<name>.json \
#       bash scripts/token_tracking_val.sh            # your own training run of the same config
#
# Needs the YTVIS shards in data/YTVIS2021/ytvis2021 (or YTVIS_SHARD_DIR); see README. ~1 h on one GPU.
set -e
cd "$(dirname "$0")/.."
EXPERIMENT=${EXPERIMENT:-autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28}
CKPT=${CKPT:-checkpoints/${EXPERIMENT}.ckpt}
OUT=${OUT:-outputs/evaluation/token_tracking/ours.json}
mkdir -p "$(dirname "$OUT")"

# Tab. B1 ("Ours")
CTX=1; RADIUS=0.35; TOPK=5; TEMP=0.1; THRESH=0.9
MERGE_THR=none; MERGE_K=6

DEBUG=false PYTHONUNBUFFERED=1 python -m src.scripts.eval_token_tracking \
    --experiment "$EXPERIMENT" --ckpt "$CKPT" --split val --mask_source ablation --eval_size 518 \
    --context_length $CTX --neighbor_radius $RADIUS --top_k $TOPK \
    --temperature $TEMP --link_threshold $THRESH \
    --merge_threshold $MERGE_THR --merge_k $MERGE_K --merge_discovery \
    --out "$OUT" --per_video_out "${OUT%.json}_per_video.json" "$@"
