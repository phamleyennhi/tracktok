"""Object-discovery & tracking evaluation for the k-means token autoencoder.

Pipeline (see src/eval_tracking/*):
    1. Tile each full YTVIS video into 4-frame clips; tokenise each clip
       (k-means over V-JEPA2 patches) -> per-clip token maps + bottleneck z.
    2. TOKEN PURITY (per clip, bg ignored): does each token map to a single GT
       object identity?
    3. OBJECT DISCOVERY (per frame): FG-ARI + mBO on the raw token maps -- token
       ids need NOT be consistent across frames (less strict than slot attention).
       With --merge_discovery, per-frame FG-ARI/mBO are ALSO scored on the merged
       tokens (below), per config, so the same clusters back both discovery and
       tracking (the fair per-frame analog of a per-slot method); the raw-token
       numbers stay as the config-independent baseline.
    4. TRACKING (whole video): link per-clip tokens into global identities by
       cosine similarity of z (causal, within a context length, neighborhood-gated,
       top-K soft vote), optionally MERGE the resulting tracks into object-level
       clusters (unsupervised agglomeration on track z-embeddings), then FG-ARI +
       mBO + J&F on the merged track map. Merging counters over-segmentation (token
       budget > #objects), which otherwise depresses the object-level metrics.

Linking hyperparameters (context_length, neighbor_radius, top_k, temperature,
link_threshold) plus the merge stage (merge_threshold, merge_k) can be swept by
passing comma-separated lists; features are extracted once per video and the
linking result is cached across the merge sub-grid, so sweeping is cheap.

Example (probe on a train subset, then eval best on val):
    python -m src.scripts.eval_token_tracking \
        --experiment autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28 \
        --split train --limit 50 \
        --context_length 1,2,4 --top_k 1,5 --temperature 0.05,0.1 \
        --neighbor_radius 0.2,none --link_threshold 0.4,0.6 \
        --out outputs/evaluation/token_tracking_probe.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.eval_tracking import seg_metrics as M
from src.eval_tracking.extract import build_autoencoder, extract_video
from src.eval_tracking.token_linking import (
    LinkConfig,
    apply_merge_final_n,
    build_merge_tree,
    link_tokens_pre,
    merge_final_n,
    precompute_links,
)
from src.eval_tracking.ytvis_eval_data import SHARD_DIR, iter_eval_videos


# ------------------------------------------------------------------ pred maps
def build_pred_local(vt, T: int) -> torch.Tensor:
    """Per-frame token map with clip-unique ids (for per-frame discovery metrics)."""
    es = vt.eval_size
    pred = torch.zeros(T, es, es, dtype=torch.long)
    for c, start in enumerate(vt.clip_starts):
        v = vt.clip_valid[c]
        pred[start:start + v] = vt.local_maps[c] + c * vt.K   # offset so clips don't share ids
    return pred


def build_pred_track(vt, track_ids, T: int) -> torch.Tensor:
    """Per-frame global track-id map (for whole-video tracking metrics)."""
    es = vt.eval_size
    pred = torch.zeros(T, es, es, dtype=torch.long)
    for c, start in enumerate(vt.clip_starts):
        v = vt.clip_valid[c]
        pred[start:start + v] = track_ids[c][vt.local_maps[c]]
    return pred


# ------------------------------------------------------------------ metrics
def purity_for_video(vt, gt, ignore, device="cpu") -> tuple[float, float]:
    """Return (sum n_dom, sum n_fg) over the video's clips (pixel-weighted purity)."""
    n_dom, n_fg = 0.0, 0.0
    for c, start in enumerate(vt.clip_starts):
        v = vt.clip_valid[c]
        r = M.token_purity(vt.local_maps[c].to(device), gt[start:start + v], ignore[start:start + v])
        if r is not None:
            n_dom += r["n_dom"]
            n_fg += r["n_fg"]
    return n_dom, n_fg


def parse_grid(args) -> list[LinkConfig]:
    def flist(s):
        return [float(x) for x in str(s).split(",")]

    def ilist(s):
        return [int(x) for x in str(s).split(",")]

    def rlist(s):
        return [None if str(x).lower() == "none" else float(x) for x in str(s).split(",")]

    def iklist(s):  # int list that also accepts "none" (no cap)
        return [None if str(x).lower() == "none" else int(x) for x in str(s).split(",")]

    grid = itertools.product(
        ilist(args.context_length),
        rlist(args.neighbor_radius),
        ilist(args.top_k),
        flist(args.temperature),
        flist(args.link_threshold),
        rlist(args.merge_threshold),
        iklist(args.merge_k),
    )
    return [
        LinkConfig(
            context_length=cl, neighbor_radius=nr, top_k=tk, temperature=tp, link_threshold=lt,
            merge_threshold=mt, merge_k=mk,
        )
        for cl, nr, tk, tp, lt, mt, mk in grid
    ]


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--experiment",
                     help="tokenizer training experiment, e.g. autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28 "
                          "(architecture from its config, weights from checkpoints/<experiment>.ckpt)")
    src.add_argument("--run_dir", help="your own training run directory (outputs/<experiment>/<run_id>)")
    ap.add_argument("--ckpt", default=None,
                    help="explicit checkpoint path (default: checkpoints/<experiment>.ckpt, or "
                         "<run_dir>/checkpoints/last.ckpt)")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--shard_dir", default=SHARD_DIR,
                    help="dir with the SlotContrast YTVIS-2021 webdataset shards (ytvis-{train,validation}-*.tar)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval_size", type=int, default=518,
                    help="resolution metrics are computed at; 518 matches the slotcontrast "
                         "YTVIS eval (GT resized to input_size). Use 128 for faster iteration.")
    ap.add_argument("--mask_source", default="ablation", choices=["ablation", "kmeans"],
                    help="token->pixel attribution: 'ablation' (canonical ownership, "
                         "reflects transformed tokens) or 'kmeans' (raw seeding assignment)")
    ap.add_argument("--decode_chunk", type=int, default=14, help="tokens decoded per batch (ablation)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per_video_out", default=None,
                    help="also write per-video metrics (key, purity, discovery, per-config tracking) as JSON")
    ap.add_argument("--no_jf", action="store_true", help="skip J&F (boundary) for speed")
    # distributed sweep: partition the split's tar files across array tasks
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--gt_dir", default=None,
                    help="dir of per-video GT masks (<key>.npz) for splits whose shards "
                         "lack masks (the train split)")
    # linking sweep (comma-separated lists)
    ap.add_argument("--context_length", default="2")
    ap.add_argument("--neighbor_radius", default="0.3")
    ap.add_argument("--top_k", default="5")
    ap.add_argument("--temperature", default="0.1")
    ap.add_argument("--link_threshold", default="0.5")
    # optional unsupervised track-merge stage (comma lists, "none" allowed). With both set, the
    # merged cluster count is min(#clusters@merge_threshold, merge_k). Defaults => no merge.
    ap.add_argument("--merge_threshold", default="none", help="cosine-distance cutoff(s) for agglomerative track merge")
    ap.add_argument("--merge_k", default="none", help="cap(s) on #clusters after merge")
    ap.add_argument("--merge_discovery", action="store_true",
                    help="also score per-frame discovery (FG-ARI/mBO) on the MERGED map, per config "
                         "(the fair per-frame analog to slotcontrast's per-slot image metrics); the "
                         "raw-token discovery is still reported as the config-independent baseline")
    args = ap.parse_args()

    configs = parse_grid(args)
    print(f"Loading AE from {args.experiment or args.run_dir}" + (f" ({args.ckpt})" if args.ckpt else ""))
    ae, _ = build_autoencoder(args.experiment, args.device, ckpt=args.ckpt, run_dir=args.run_dir)
    print(f"Sweeping {len(configs)} linking config(s) on split={args.split} "
          f"shard={args.shard_id}/{args.num_shards} limit={args.limit} eval_size={args.eval_size}\n")

    # accumulators
    disc = defaultdict(list)             # per-frame discovery metrics
    pur_dom, pur_fg, pur_video = 0.0, 0.0, []
    track = {i: defaultdict(list) for i in range(len(configs))}
    track_ntracks = {i: [] for i in range(len(configs))}

    n_videos = 0
    per_video = []  # filled only with --per_video_out
    for vt_video in iter_eval_videos(args.split, crop=ae.input_size, eval_size=args.eval_size,
                                     limit=args.limit, shard_dir=args.shard_dir, shard_id=args.shard_id,
                                     num_shards=args.num_shards, gt_dir=args.gt_dir):
        T = vt_video.n_frames
        # metrics run on the model device so the 518 grid (and J&F's boundary op) stay fast
        gt, ignore = vt_video.gt_id.to(args.device), vt_video.ignore.to(args.device)
        if (gt > 0).sum() == 0:
            continue
        vt = extract_video(ae, vt_video.rgb, args.eval_size, args.device,
                           mask_source=args.mask_source, decode_chunk=args.decode_chunk)
        n_videos += 1
        pv = ({"key": str(vt_video.key), "n_frames": int(T), "n_objects": int(vt_video.n_objects)}
              if args.per_video_out else None)

        # ---- token purity ----
        nd, nf = purity_for_video(vt, gt, ignore, args.device)
        pur_dom += nd
        pur_fg += nf
        if nf > 0:
            pur_video.append(nd / nf)
        if pv is not None:
            pv["purity"] = float(nd / nf) if nf > 0 else None

        # ---- object discovery (per-frame) ----
        pred_local = build_pred_local(vt, T).to(args.device)
        v = M.fg_ari_per_frame(pred_local, gt, ignore)
        if v is not None:
            disc["fg_ari"].append(v)
        if pv is not None:
            pv["disc_fg_ari"] = v
        v = M.mbo(pred_local, gt, ignore, per_frame=True)
        if v is not None:
            disc["mbo"].append(v)
        if pv is not None:
            pv["disc_mbo"] = v

        # ---- tracking (per linking config) ----
        # Precompute the config-independent token similarity/distance matrices ONCE
        # per video; every config then reuses them (huge speedup for large sweeps).
        link_ctx = precompute_links(vt.z_list, vt.centroid_list, vt.valid_list)
        # Linking depends only on the 5 link params; the merge sub-grid reuses it. Cache (a) the
        # link result + agglomeration tree per link-tuple, and (b) the metrics per (link-tuple,
        # final_cluster_count): any (merge_threshold, merge_k) that cut a tree to the same count
        # yield the SAME segmentation, so the whole merge sub-grid costs only its distinct cuts.
        link_cache: dict = {}
        metric_cache: dict = {}
        for i, cfg in enumerate(configs):
            link_key = (cfg.context_length, cfg.neighbor_radius, cfg.top_k, cfg.temperature,
                        cfg.link_threshold)
            rt = link_cache.get(link_key)
            if rt is None:
                res = link_tokens_pre(link_ctx, cfg)
                rt = (res, build_merge_tree(res, link_ctx))
                link_cache[link_key] = rt
            res, tree = rt
            final_n = merge_final_n(tree, cfg.merge_threshold, cfg.merge_k)
            mkey = (link_key, final_n)
            mc = metric_cache.get(mkey)
            if mc is None:
                merged_ids, n_clusters = apply_merge_final_n(tree, res, link_ctx, final_n)
                pred_track = build_pred_track(vt, merged_ids, T).to(args.device)
                mc = {"n_clusters": n_clusters,
                      "fg_ari": M.video_fg_ari(pred_track, gt, ignore),
                      "mbo": M.mbo(pred_track, gt, ignore, per_frame=False),
                      "jf": None if args.no_jf else M.video_jf(pred_track, gt, ignore),
                      # per-frame (discovery) on the MERGED tokens: same clusters scored per-frame
                      # AND whole-video (fair vs slotcontrast's per-slot image_*).
                      "disc_fg_ari": M.fg_ari_per_frame(pred_track, gt, ignore) if args.merge_discovery else None,
                      "disc_mbo": M.mbo(pred_track, gt, ignore, per_frame=True) if args.merge_discovery else None}
                metric_cache[mkey] = mc
            track_ntracks[i].append(mc["n_clusters"])  # post-merge cluster count (== n_tracks if no merge)
            if pv is not None:
                jf = mc["jf"]
                pv.setdefault("tracking", []).append({
                    "config_idx": i, "n_clusters": int(mc["n_clusters"]),
                    "fg_ari": mc["fg_ari"], "mbo": mc["mbo"],
                    "j": None if jf is None else jf["j"], "f": None if jf is None else jf["f"],
                    "jf": None if jf is None else jf["jf"],
                    "disc_fg_ari": mc["disc_fg_ari"], "disc_mbo": mc["disc_mbo"]})
            if mc["fg_ari"] is not None:
                track[i]["fg_ari"].append(mc["fg_ari"])
            if mc["mbo"] is not None:
                track[i]["mbo"].append(mc["mbo"])
            if mc["jf"] is not None:
                track[i]["j"].append(mc["jf"]["j"])
                track[i]["f"].append(mc["jf"]["f"])
                track[i]["jf"].append(mc["jf"]["jf"])
            if mc["disc_fg_ari"] is not None:
                track[i]["disc_fg_ari"].append(mc["disc_fg_ari"])
            if mc["disc_mbo"] is not None:
                track[i]["disc_mbo"].append(mc["disc_mbo"])

        if pv is not None:
            per_video.append(pv)
        if n_videos % 10 == 0:
            print(f"  processed {n_videos} videos...")

    # ---- summarize ----
    def mean(xs):
        return float(np.mean(xs)) if xs else None

    summary = {
        "experiment": args.experiment,
        "run_dir": args.run_dir,
        "ckpt": args.ckpt,
        "split": args.split,
        "n_videos": n_videos,
        "eval_size": args.eval_size,
        "token_purity": {
            "purity_pixel_weighted": pur_dom / pur_fg if pur_fg > 0 else None,
            "purity_video_mean": mean(pur_video),
        },
        "object_discovery_per_frame": {
            "fg_ari": mean(disc["fg_ari"]),
            "mbo": mean(disc["mbo"]),
        },
        "tracking": [],
    }
    for i, cfg in enumerate(configs):
        summary["tracking"].append({
            "config": cfg.as_dict(),
            "video_fg_ari": mean(track[i]["fg_ari"]),
            "video_mbo": mean(track[i]["mbo"]),
            "video_j": mean(track[i]["j"]),
            "video_f": mean(track[i]["f"]),
            "video_jf": mean(track[i]["jf"]),
            "n_tracks_mean": mean(track_ntracks[i]),
            # per-frame discovery on the merged tokens (None unless --merge_discovery)
            "disc_fg_ari": mean(track[i]["disc_fg_ari"]),
            "disc_mbo": mean(track[i]["disc_mbo"]),
        })

    # Aggregatable accumulators (sums + counts) so per-shard JSONs can be merged
    # into split-level means. Config order matches `configs` across all shards.
    def _s(xs):
        return float(sum(xs))

    summary["aggregatable"] = {
        "n_videos": n_videos,
        "purity": {"n_dom": float(pur_dom), "n_fg": float(pur_fg),
                   "video_sum": _s(pur_video), "video_count": len(pur_video)},
        "discovery": {"fg_ari_sum": _s(disc["fg_ari"]), "fg_ari_count": len(disc["fg_ari"]),
                      "mbo_sum": _s(disc["mbo"]), "mbo_count": len(disc["mbo"])},
        "configs": [
            {"config": cfg.as_dict(),
             "fg_ari_sum": _s(track[i]["fg_ari"]), "fg_ari_count": len(track[i]["fg_ari"]),
             "mbo_sum": _s(track[i]["mbo"]), "mbo_count": len(track[i]["mbo"]),
             "jf_sum": _s(track[i]["jf"]), "jf_count": len(track[i]["jf"]),
             "disc_fg_ari_sum": _s(track[i]["disc_fg_ari"]), "disc_fg_ari_count": len(track[i]["disc_fg_ari"]),
             "disc_mbo_sum": _s(track[i]["disc_mbo"]), "disc_mbo_count": len(track[i]["disc_mbo"]),
             "n_tracks_sum": _s(track_ntracks[i]), "n_tracks_count": len(track_ntracks[i])}
            for i, cfg in enumerate(configs)
        ],
    }

    # sort tracking configs by video J&F (fallback fg_ari) descending
    key = "video_jf" if not args.no_jf else "video_fg_ari"
    summary["tracking"].sort(key=lambda d: (d[key] is not None, d[key] or -1), reverse=True)

    print("\n===== SUMMARY =====")
    print(f"videos: {n_videos}")
    if n_videos == 0:
        print("WARNING: 0 videos with ground-truth masks were processed "
              "(does this split have segmentations?).")
    tp = summary["token_purity"]
    print(f"TOKEN PURITY  pixel-weighted={_f(tp['purity_pixel_weighted'])}  "
          f"video-mean={_f(tp['purity_video_mean'])}")
    od = summary["object_discovery_per_frame"]
    print(f"DISCOVERY(per-frame, raw tokens)  FG-ARI={_f(od['fg_ari'])}  mBO={_f(od['mbo'])}")
    print("TRACKING(whole-video), best configs first:")
    for d in summary["tracking"][:10]:
        c = d["config"]
        extra = ""
        if args.merge_discovery:
            extra = f" | disc(merged) FG-ARI={_f(d['disc_fg_ari'])} mBO={_f(d['disc_mbo'])}"
        print(f"  ctx={c['context_length']} r={c['neighbor_radius']} k={c['top_k']} "
              f"T={c['temperature']} thr={c['link_threshold']} "
              f"mThr={c['merge_threshold']} mK={c['merge_k']} | "
              f"FG-ARI={_f(d['video_fg_ari'])} mBO={_f(d['video_mbo'])} "
              f"J&F={_f(d['video_jf'])} nclust={_f(d['n_tracks_mean'],1)}{extra}")

    if args.per_video_out:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.per_video_out)), exist_ok=True)
        with open(args.per_video_out, "w") as f:
            json.dump({"split": args.split, "eval_size": args.eval_size, "n_videos": n_videos,
                       "configs": [cfg.as_dict() for cfg in configs], "videos": per_video}, f, indent=1)
        print(f"wrote {args.per_video_out} ({len(per_video)} videos)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nwrote {args.out}")


def _f(x, nd=4):
    return f"{x:.{nd}f}" if x is not None else "  -  "


if __name__ == "__main__":
    main()
