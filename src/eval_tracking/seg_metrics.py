"""Segmentation metrics for token-based object discovery and tracking.

Two families of metrics are provided:

Object discovery (per-frame, identity across frames does NOT matter)
    - fg_ari_per_frame:  foreground Adjusted Rand Index, each frame scored
      independently then averaged.
    - mbo_per_frame:     mean Best-Overlap IoU, each frame scored independently.
    These consume the *raw per-clip token maps* (token ids need not be
    consistent across frames/clips).

Tracking (whole-video, identity across frames MUST be consistent)
    - video_fg_ari / video_mbo / video_jf: computed on a single label map for
      the whole video, so a predicted id must stay on the same object across
      all frames to score well. These consume the *merged track-id map*.

Token purity (diagnostic)
    - token_purity: fraction of each token's foreground area that falls on its
      single dominant ground-truth object, background pixels ignored.

The low-level ARI / IoU / boundary-F-measure routines are adapted to PyTorch
from the SAVi / DAVIS references, matching the slotcontrast baseline
(`slotcontrast/metrics.py` in https://github.com/martius-lab/slotcontrast) so numbers are
directly comparable.

Conventions
    pred:  integer label map, LongTensor of shape (T, H, W). Values are token
           ids (discovery) or global track ids (tracking); every pixel has a
           label (hard partition), so there is no "background" prediction.
    gt:    integer instance map, LongTensor of shape (T, H, W) with 0 = background
           and 1..O = object/track identities. Overlap handling is done by the
           caller when building `gt` (overlap pixels may be set to a sentinel and
           passed via `ignore_mask`).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor

# --------------------------------------------------------------------------- #
#  one-hot helpers                                                            #
# --------------------------------------------------------------------------- #


def _to_onehot(labels: Tensor, num_classes: int) -> Tensor:
    """labels (P,) long in [0, num_classes) -> (P, num_classes) float."""
    oh = torch.zeros(labels.shape[0], num_classes, dtype=torch.float64, device=labels.device)
    oh.scatter_(1, labels.reshape(-1, 1), 1.0)
    return oh


def _pred_onehot(pred_flat: Tensor) -> Tensor:
    """Dense one-hot of a hard predicted partition, using only the ids present.

    Returns (P, n_pred) one-hot, guaranteeing exactly one 1 per row.
    """
    uniq, remap = torch.unique(pred_flat, return_inverse=True)
    return _to_onehot(remap, uniq.numel())


def _gt_onehot(gt_flat: Tensor, ignore_flat: Optional[Tensor] = None) -> Tensor:
    """One-hot of ground-truth *objects only* (background/ignored -> all-zero row).

    Value 0 is background; ids 1..O are objects. Returns (P, O). Foreground rows
    are one-hot; background and ignored rows are all-zero (treated as unlabeled
    by ARI / dropped by IoU), which yields the standard *foreground* metrics.
    """
    P = gt_flat.shape[0]
    max_id = int(gt_flat.max().item()) if P > 0 else 0
    oh = torch.zeros(P, max_id, dtype=torch.float64, device=gt_flat.device)
    fg = gt_flat > 0
    if ignore_flat is not None:
        fg = fg & (~ignore_flat)
    idx = gt_flat[fg] - 1  # object ids -> 0-based columns
    oh[fg.nonzero(as_tuple=True)[0], idx] = 1.0
    return oh


# --------------------------------------------------------------------------- #
#  Adjusted Rand Index (foreground)                                           #
# --------------------------------------------------------------------------- #


def adjusted_rand_index(true_mask: Tensor, pred_mask: Tensor) -> Tensor:
    """ARI for one-hot cluster assignments. Adapted from the SAVi Jax impl.

    Args:
        true_mask: (B, P, C) binary, one-hot with missing values (all-zero rows)
            allowed -> those points are excluded (gives foreground ARI).
        pred_mask: (B, P, K) binary, one-hot.
    Returns:
        (B,) ARI scores.
    """
    N = torch.einsum("bpc,bpk->bck", true_mask, pred_mask)
    A = N.sum(-1)  # (B, C)
    B = N.sum(-2)  # (B, K)
    num_points = A.sum(1)

    rindex = (N * (N - 1)).sum([1, 2])
    aindex = (A * (A - 1)).sum(1)
    bindex = (B * (B - 1)).sum(1)
    expected = aindex * bindex / torch.clip(num_points * (num_points - 1), min=1)
    max_rindex = (aindex + bindex) / 2
    denom = max_rindex - expected
    ari = (rindex - expected) / denom
    return torch.where(denom != 0.0, ari, torch.ones_like(ari))


def _frame_fg_ari(pred_hw: Tensor, gt_hw: Tensor, ignore_hw: Optional[Tensor]) -> Optional[float]:
    """Foreground ARI for a single frame. None if the frame has no fg object."""
    gt_oh = _gt_onehot(gt_hw.reshape(-1), None if ignore_hw is None else ignore_hw.reshape(-1))
    if gt_oh.shape[1] == 0 or gt_oh.sum() == 0:
        return None
    pred_oh = _pred_onehot(pred_hw.reshape(-1))
    val = adjusted_rand_index(gt_oh[None], pred_oh[None])[0]
    return float(val)


def fg_ari_per_frame(pred: Tensor, gt: Tensor, ignore: Optional[Tensor] = None) -> Optional[float]:
    """Object-discovery FG-ARI: mean over frames scored independently."""
    vals = []
    for t in range(pred.shape[0]):
        v = _frame_fg_ari(pred[t], gt[t], None if ignore is None else ignore[t])
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


def video_fg_ari(pred: Tensor, gt: Tensor, ignore: Optional[Tensor] = None) -> Optional[float]:
    """Tracking FG-ARI: all frames pooled into one clustering problem.

    Identity switches across frames are penalised because points from every
    frame share one predicted-cluster / true-cluster contingency table.
    """
    gt_oh = _gt_onehot(gt.reshape(-1), None if ignore is None else ignore.reshape(-1))
    if gt_oh.shape[1] == 0 or gt_oh.sum() == 0:
        return None
    pred_oh = _pred_onehot(pred.reshape(-1))
    return float(adjusted_rand_index(gt_oh[None], pred_oh[None])[0])


# --------------------------------------------------------------------------- #
#  IoU / mean Best Overlap                                                     #
# --------------------------------------------------------------------------- #


def _pairwise_iou(true_oh: Tensor, pred_oh: Tensor) -> Tensor:
    """true_oh (P,C), pred_oh (P,K) -> (C,K) IoU (0 where union==0)."""
    tp = true_oh.t() @ pred_oh                    # (C,K)
    n_true = true_oh.sum(0)[:, None]              # (C,1)
    n_pred = pred_oh.sum(0)[None, :]              # (1,K)
    union = n_true + n_pred - tp
    iou = torch.where(union > 0, tp / union, torch.zeros_like(tp))
    return iou


def mbo(pred: Tensor, gt: Tensor, ignore: Optional[Tensor], per_frame: bool) -> Optional[float]:
    """mean Best-Overlap IoU (each GT object matched to its best pred, overlap).

    per_frame=True  -> discovery mBO (each frame independent, then averaged).
    per_frame=False -> tracking mBO (whole video, single best match per object).
    """
    def _one(pred_x: Tensor, gt_x: Tensor, ign_x: Optional[Tensor]) -> Optional[float]:
        gt_oh = _gt_onehot(gt_x.reshape(-1), None if ign_x is None else ign_x.reshape(-1))
        active = gt_oh.sum(0) > 0
        if active.sum() == 0:
            return None
        pred_oh = _pred_onehot(pred_x.reshape(-1))
        iou = _pairwise_iou(gt_oh[:, active], pred_oh)   # (C_active, K)
        best = iou.max(dim=1).values                     # best pred per gt object
        return float(best.mean())

    if not per_frame:
        return _one(pred, gt, ignore)
    vals = []
    for t in range(pred.shape[0]):
        v = _one(pred[t], gt[t], None if ignore is None else ignore[t])
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


# --------------------------------------------------------------------------- #
#  Boundary F-measure + J&F (video, Hungarian matched)                        #
# --------------------------------------------------------------------------- #


def _masks_to_boundaries(masks: Tensor, dilation_ratio: float = 0.02) -> Tensor:
    """masks (M,H,W) binary float -> boundary masks (M,H,W). Adapted from DAVIS."""
    if masks.numel() == 0:
        return masks
    _, h, w = masks.shape
    dil = max(1, int(round(dilation_ratio * math.sqrt(h * h + w * w))))
    ks = dil * 2 + 1
    m = masks.unsqueeze(1).float()
    selem = torch.ones((1, 1, ks, ks), device=m.device, dtype=m.dtype)
    eroded = torch.nn.functional.conv2d(m, selem, padding=dil)
    eroded = (eroded == selem.sum()).to(m.dtype)
    return (m - eroded).clamp(min=0).squeeze(1)


def _pairwise_boundary_f(true_masks: Tensor, pred_masks: Tensor) -> Tensor:
    """true (C,H,W), pred (K,H,W) binary -> (C,K) boundary F-measure."""
    tb = _masks_to_boundaries(true_masks).reshape(true_masks.shape[0], -1)   # (C,P)
    pb = _masks_to_boundaries(pred_masks).reshape(pred_masks.shape[0], -1)   # (K,P)
    tp = tb @ pb.t()                       # (C,K)
    n_pred = pb.sum(1)[None, :]
    n_true = tb.sum(1)[:, None]
    precision = torch.where(n_pred > 0, tp / n_pred, torch.zeros_like(tp))
    recall = torch.where(n_true > 0, tp / n_true, torch.zeros_like(tp))
    denom = precision + recall
    return torch.where(denom > 0, 2 * precision * recall / denom, torch.zeros_like(tp))


def video_jf(pred: Tensor, gt: Tensor, ignore: Optional[Tensor] = None) -> Optional[dict]:
    """DAVIS-style J&F for the whole video with one Hungarian match per object.

    J (region IoU) and F (boundary F-measure) are averaged over frames, then
    predicted tracks are matched to GT objects to maximise (J+F)/2.
    """
    from scipy.optimize import linear_sum_assignment

    T, H, W = pred.shape
    obj_ids = [i for i in range(1, int(gt.max().item()) + 1) if (gt == i).any()]
    if not obj_ids:
        return None
    pred_ids = torch.unique(pred).tolist()

    # Per-frame J and F averaged over frames -> (C, K)
    C, K = len(obj_ids), len(pred_ids)
    J = torch.zeros(C, K, dtype=torch.float64, device=pred.device)
    Fb = torch.zeros(C, K, dtype=torch.float64, device=pred.device)
    valid_frames = 0
    for t in range(T):
        gt_t = gt[t]
        keep = torch.ones_like(gt_t, dtype=torch.bool) if ignore is None else ~ignore[t]
        true_masks = torch.stack([((gt_t == o) & keep).double() for o in obj_ids])   # (C,H,W)
        pred_masks = torch.stack([((pred[t] == p) & keep).double() for p in pred_ids])  # (K,H,W)
        if true_masks.sum() == 0:
            continue
        valid_frames += 1
        tf = true_masks.reshape(C, -1)
        pf = pred_masks.reshape(K, -1)
        inter = tf @ pf.t()
        union = tf.sum(1)[:, None] + pf.sum(1)[None, :] - inter
        J += torch.where(union > 0, inter / union, torch.zeros_like(inter))
        Fb += _pairwise_boundary_f(true_masks, pred_masks)
    if valid_frames == 0:
        return None
    J /= valid_frames
    Fb /= valid_frames
    JF = (J + Fb) / 2

    ri, ci = linear_sum_assignment(JF.cpu().numpy(), maximize=True)
    return {
        "j": float(J[ri, ci].sum() / C),
        "f": float(Fb[ri, ci].sum() / C),
        "jf": float(JF[ri, ci].sum() / C),
    }


# --------------------------------------------------------------------------- #
#  Token purity                                                               #
# --------------------------------------------------------------------------- #


def token_purity(pred: Tensor, gt: Tensor, ignore: Optional[Tensor] = None) -> Optional[dict]:
    """Cluster purity of predicted tokens vs GT object identities (bg ignored).

    For each predicted token k, let its foreground pixels (GT object, non-ignored)
    be n_k, and m_k the count of its single dominant GT object. Overall purity is
    sum_k m_k / sum_k n_k -- the fraction of foreground token area that agrees with
    the token's majority object. Also returns the size-weighted mean per-token
    purity distribution and the mean number of tokens covering each object.
    """
    fg = gt > 0
    if ignore is not None:
        fg = fg & (~ignore)
    if fg.sum() == 0:
        return None
    pred_f = pred[fg].reshape(-1)
    gt_f = gt[fg].reshape(-1)

    pred_ids = torch.unique(pred_f)
    obj_ids = torch.unique(gt_f)
    n_obj = int(obj_ids.max().item()) + 1

    total_dom, total = 0.0, 0.0
    per_token = []
    obj_covered_by = {int(o): set() for o in obj_ids.tolist()}
    for k in pred_ids.tolist():
        m = pred_f == k
        n_k = int(m.sum())
        if n_k == 0:
            continue
        counts = torch.bincount(gt_f[m], minlength=n_obj)
        dom = int(counts.max())
        dom_obj = int(counts.argmax())
        total_dom += dom
        total += n_k
        per_token.append(dom / n_k)
        obj_covered_by[dom_obj].add(k)

    tokens_per_object = [len(v) for o, v in obj_covered_by.items() if o != 0 and len(v) > 0]
    return {
        "purity": total_dom / total,
        "purity_token_mean": float(np.mean(per_token)) if per_token else None,
        "n_pred_tokens_fg": len(per_token),
        "tokens_per_object_mean": float(np.mean(tokens_per_object)) if tokens_per_object else None,
        "n_fg": total,          # foreground pixel count (denominator, for pixel-weighted aggregation)
        "n_dom": total_dom,     # dominant-object pixel count (numerator)
    }
