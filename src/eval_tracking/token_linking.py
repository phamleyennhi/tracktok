"""Causal token-to-token linking across clips (non-parametric track building).

The autoencoder tokenises each 4-frame clip independently, so a token id is only
meaningful *within* its clip: the same object is described by different token ids
in different clips. To recover temporally-consistent object identities we link
tokens across clips using the cosine similarity of their bottleneck embeddings.

For each clip ``c`` (processed in temporal order) and each of its tokens ``k``:

  1. Gather candidate tokens from the previous ``context_length`` clips.
  2. Keep only candidates whose spatial footprint centroid lies within
     ``neighbor_radius`` of token ``k`` (the "neighborhood mask size"); this
     restricts linking to spatially-plausible matches. ``None`` disables gating.
  3. Take the ``top_k`` candidates most similar to ``k`` (cosine similarity of
     the 64-d bottleneck embedding).
  4. Convert similarities to weights with ``softmax(sim / temperature)`` and sum
     the weights per already-assigned track id (a soft k-NN vote).
  5. If the best-matching track's peak cosine similarity is >= ``link_threshold``,
     token ``k`` inherits that track id; otherwise it starts a new track (this is
     what lets objects that appear only later in the video get their own identity).

Clip 0's tokens all seed new tracks. The result is one global track id per
(clip, token), which the caller paints back onto pixels to obtain a
temporally-consistent instance segmentation for the tracking metrics.

All inputs are small (~28 tokens x a handful of clips) so this runs on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LinkConfig:
    context_length: int = 2       # number of previous clips to compare against (1 clip = 4 frames)
    neighbor_radius: Optional[float] = 0.3  # max centroid distance in normalized [0,1] coords; None = no gate
    top_k: int = 5                # number of most-similar prior tokens to vote with
    temperature: float = 0.1      # softmax temperature over cosine similarities
    link_threshold: float = 0.5   # min peak cosine similarity to join an existing track (else new track)
    # Optional post-linking track MERGE (unsupervised, agglomerative on track z-embeddings). This is a
    # second stage that groups whole tracks belonging to the same object, reducing over-segmentation so
    # the object-level metrics (FG-ARI / mBO / J&F) are not penalised for a token budget > #objects.
    merge_threshold: Optional[float] = None  # cosine-DISTANCE cutoff (avg linkage); None = no threshold cut
    merge_k: Optional[int] = None            # cap on #clusters after merge (min(k, n_tracks)); None = no cap
    # merge semantics: with both set, #clusters = min(n_clusters@threshold, merge_k). Both None => no merge.

    def as_dict(self) -> dict:
        return {
            "context_length": self.context_length,
            "neighbor_radius": self.neighbor_radius,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "link_threshold": self.link_threshold,
            "merge_threshold": self.merge_threshold,
            "merge_k": self.merge_k,
        }


@dataclass
class LinkResult:
    track_ids: List[Tensor]   # per clip: (n_tokens_c,) long, global track id (-1 for invalid tokens)
    n_tracks: int
    track_of: Tensor          # (G,) long, global track id per valid global token (for post-hoc merging)


@dataclass
class LinkContext:
    """Per-video, config-INDEPENDENT precompute reused across all sweep configs.

    Flattens valid tokens into a global index (clip-major, then token order), and
    precomputes the pairwise cosine similarity ``S`` and centroid distance ``D``
    (both config-independent) so each config's linking is cheap matrix lookups
    instead of re-running per-candidate dot products in Python.
    """
    n_clips: int
    n_per_clip: List[int]          # tokens per clip (incl. invalid)
    clip_local_to_g: List[Tensor]  # per clip, (n_c,) global idx or -1 (invalid)
    clip_start: List[int]          # clip_start[c] = #valid tokens in clips < c; len n_clips+1
    g_clip: Tensor                 # (G,) clip index per global token
    S: Tensor                      # (G, G) cosine similarity
    D: Tensor                      # (G, G) centroid distance
    Zn: Tensor                     # (G, Dz) L2-normalized bottleneck embeddings (for track merging)
    G: int


def precompute_links(
    z_list: List[Tensor],
    centroid_list: List[Tensor],
    valid_list: List[Tensor],
) -> LinkContext:
    """Build the per-video LinkContext (call ONCE, reuse for every config)."""
    n_clips = len(z_list)
    g_zn, g_cen, g_clip = [], [], []
    clip_local_to_g, n_per_clip, clip_start = [], [], [0]
    gidx = 0
    for c in range(n_clips):
        zc = F.normalize(z_list[c].float(), dim=-1)
        cen, val = centroid_list[c], valid_list[c]
        n_c = zc.shape[0]
        loc2g = torch.full((n_c,), -1, dtype=torch.long)
        for k in range(n_c):
            if bool(val[k]):
                loc2g[k] = gidx
                g_zn.append(zc[k]); g_cen.append(cen[k]); g_clip.append(c)
                gidx += 1
        clip_local_to_g.append(loc2g)
        n_per_clip.append(n_c)
        clip_start.append(gidx)
    G = gidx
    if G == 0:
        S = torch.zeros(0, 0); D = torch.zeros(0, 0); gc = torch.zeros(0, dtype=torch.long)
        Zn = torch.zeros(0, 0)
    else:
        Zn = torch.stack(g_zn)            # (G, D)
        Cen = torch.stack(g_cen)          # (G, 2)
        S = Zn @ Zn.t()                   # (G, G) cosine sim (z already normalized)
        D = torch.cdist(Cen, Cen)         # (G, G) centroid distance
        gc = torch.tensor(g_clip)
    return LinkContext(n_clips, n_per_clip, clip_local_to_g, clip_start, gc, S, D, Zn, G)


def link_tokens_pre(ctx: LinkContext, cfg: LinkConfig) -> LinkResult:
    """Link using a precomputed LinkContext. Semantically identical to link_tokens.

    Candidates for token g (in clip c) are the valid tokens of clips [c-L, c-1],
    which are a contiguous global-index range ``[clip_start[c-L], clip_start[c])``
    (global order is clip-major). Neighborhood gating, top-K, softmax vote and the
    peak-similarity threshold then match the reference implementation exactly.
    """
    G = ctx.G
    track_of = torch.full((G,), -1, dtype=torch.long)
    next_id = 0
    S, D = ctx.S, ctx.D
    for g in range(G):
        c = int(ctx.g_clip[g])
        lo = ctx.clip_start[max(0, c - cfg.context_length)]
        hi = ctx.clip_start[c]                       # candidates: clips [c-L, c-1]
        if hi <= lo:
            track_of[g] = next_id; next_id += 1
            continue
        cand = torch.arange(lo, hi)
        if cfg.neighbor_radius is not None:
            cand = cand[D[g, lo:hi] <= cfg.neighbor_radius]
        if cand.numel() == 0:
            track_of[g] = next_id; next_id += 1
            continue
        sims = S[g, cand]
        top_s, top_i = sims.topk(min(cfg.top_k, sims.numel()))
        top_tracks = track_of[cand[top_i]]
        w = torch.softmax(top_s / cfg.temperature, dim=0)
        best_track, best_vote, best_peak = -1, -1.0, -1.0
        for tr in torch.unique(top_tracks).tolist():
            m = top_tracks == tr
            vote = float(w[m].sum())
            if vote > best_vote:
                best_track, best_vote, best_peak = tr, vote, float(top_s[m].max())
        if best_peak >= cfg.link_threshold:
            track_of[g] = best_track
        else:
            track_of[g] = next_id; next_id += 1

    track_ids = []
    for c, loc2g in enumerate(ctx.clip_local_to_g):
        ids = torch.full((ctx.n_per_clip[c],), -1, dtype=torch.long)
        vmask = loc2g >= 0
        ids[vmask] = track_of[loc2g[vmask]]
        track_ids.append(ids)
    return LinkResult(track_ids=track_ids, n_tracks=next_id, track_of=track_of)


@dataclass
class MergeTree:
    """Per-(video, link-config) agglomeration tree, cached so the (merge_threshold, merge_k)
    sub-grid is a set of cheap cuts instead of rebuilding the linkage every config."""
    Z: object   # scipy linkage matrix, or None when n_tracks <= 1 (nothing to merge)
    n: int      # n_tracks (pre-merge)


def build_merge_tree(res: LinkResult, ctx: LinkContext) -> MergeTree:
    """Agglomerate whole tracks by average linkage on cosine distance of their z-embeddings.

    Each track is embedded as the L2-normalized mean of its tokens' bottleneck embeddings
    (``ctx.Zn``) -- the same signal used for linking. The resulting linkage is config-independent;
    cutting it at a level is what ``merge_final_n`` / ``apply_merge_final_n`` do.
    """
    n = res.n_tracks
    if n <= 1:
        return MergeTree(Z=None, n=n)

    track_emb = torch.zeros(n, ctx.Zn.shape[1], dtype=ctx.Zn.dtype)
    track_emb.index_add_(0, res.track_of, ctx.Zn)
    counts = torch.zeros(n).index_add_(0, res.track_of, torch.ones(res.track_of.shape[0]))
    track_emb = F.normalize(track_emb / counts.clamp(min=1)[:, None], dim=-1)

    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    dist = (1.0 - track_emb @ track_emb.t()).clamp(min=0.0)
    dist.fill_diagonal_(0.0)
    return MergeTree(Z=linkage(squareform(dist.numpy(), checks=False), method="average"), n=n)


def merge_final_n(tree: MergeTree, merge_threshold: Optional[float], merge_k: Optional[int]) -> int:
    """Final cluster count for a cut = ``min(n_clusters@merge_threshold, merge_k)`` (each optional).

    Returns ``tree.n`` (i.e. no merge) when both are None or nothing can be merged. Cheap: this is
    what the eval loop keys its metric cache on, so equal cuts of the same tree are computed once.
    """
    n = tree.n
    if (merge_threshold is None and merge_k is None) or n <= 1:
        return n
    from scipy.cluster.hierarchy import fcluster

    n_tau = n
    if merge_threshold is not None:
        n_tau = int(fcluster(tree.Z, t=merge_threshold, criterion="distance").max())
    cap = min(merge_k, n) if merge_k is not None else n
    return max(1, min(n_tau, cap))


def apply_merge_final_n(tree: MergeTree, res: LinkResult, ctx: LinkContext, final_n: int):
    """Cut the tree to ``final_n`` clusters and relabel pixels. Returns ``(track_ids, n_clusters)``
    in the same per-clip format as ``LinkResult.track_ids``. ``final_n >= n_tracks`` => pass-through."""
    n = tree.n
    if tree.Z is None or final_n >= n:
        return res.track_ids, n
    from scipy.cluster.hierarchy import fcluster

    labels = fcluster(tree.Z, t=final_n, criterion="maxclust") - 1  # old track id -> merged id, 0-based
    labels = torch.as_tensor(labels, dtype=torch.long)
    new_track_of = labels[res.track_of]

    merged_ids = []
    for c, loc2g in enumerate(ctx.clip_local_to_g):
        ids = torch.full((ctx.n_per_clip[c],), -1, dtype=torch.long)
        vmask = loc2g >= 0
        ids[vmask] = new_track_of[loc2g[vmask]]
        merged_ids.append(ids)
    return merged_ids, int(labels.max().item()) + 1


def merge_tracks(res: LinkResult, ctx: LinkContext, cfg: LinkConfig):
    """Convenience wrapper: build the tree, pick the cut, apply it (single-config use / tests).

    For sweeps, build the tree once per link-config and reuse it across the merge sub-grid via
    ``build_merge_tree`` + ``merge_final_n`` + ``apply_merge_final_n`` (dedup metrics by final_n).

    Returns ``(track_ids, n_clusters)``. ``merge_threshold=None, merge_k=None`` is an exact
    pass-through (merging only ever reduces the cluster count).
    """
    tree = build_merge_tree(res, ctx)
    final_n = merge_final_n(tree, cfg.merge_threshold, cfg.merge_k)
    return apply_merge_final_n(tree, res, ctx, final_n)


def link_tokens(
    z_list: List[Tensor],
    centroid_list: List[Tensor],
    valid_list: List[Tensor],
    cfg: LinkConfig,
) -> LinkResult:
    """Link per-clip tokens into global tracks (single-config convenience wrapper).

    For sweeps, call ``precompute_links`` once per video and ``link_tokens_pre``
    per config instead -- that reuses the config-independent similarity matrices.

    Args:
        z_list:        per clip, (n_c, D) bottleneck embeddings.
        centroid_list: per clip, (n_c, 2) normalized (y, x) footprint centroids.
        valid_list:    per clip, (n_c,) bool -- token covers >=1 valid pixel.
        cfg:           linking hyperparameters.
    """
    return link_tokens_pre(precompute_links(z_list, centroid_list, valid_list), cfg)
