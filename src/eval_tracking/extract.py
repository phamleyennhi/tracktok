"""Load the k-means autoencoder and tokenise full videos.

A full video is tiled into consecutive ``frame_num`` (=4) clips; each clip is
encoded independently (k-means runs per clip, so token ids are clip-local). For
every clip we keep:

    z            : (K, 64)  bottleneck token embeddings (identity features)
    local_map    : (valid, es, es) per-frame token-id map at metric resolution
    centroid     : (K, 2)   normalized (y, x) footprint centroid  (for neighbor gate)
    valid        : (K,)     bool -- token covers >=1 valid (non-padded) pixel

Determinism: ``kmeans_deterministic=True`` seeds k-means identically for the
``_kmeans_with_assignments`` call (used for the token map) and the ``encode``
call (used for z), so ``z[k]`` and token id ``k`` refer to the same cluster.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import Tensor

from src.config import experiment_autoencoder_config, released_checkpoint
from src.model_wrapper.autoencoder import _autoencoder_registry, get_autoencoder
from src.model_wrapper.autoencoder.autoencoder import EncoderOutput


def build_autoencoder(
    experiment: str | None = None,
    device: str = "cuda",
    ckpt: str | None = None,
    run_dir: str | None = None,
):
    """Build the AE and load its weights.

    experiment: a tokenizer training experiment, e.g. ``autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28``;
        the architecture comes from config/experiment/<experiment>.yaml and the weights default to the
        released ``checkpoints/<experiment>.ckpt``.
    run_dir: alternatively, a training run directory of your own (``outputs/<experiment>/<run_id>``);
        the architecture comes from ``<run_dir>/.hydra/config.yaml`` and the weights default to
        ``<run_dir>/checkpoints/last.ckpt``.
    ckpt: optional explicit checkpoint path (overrides the defaults above).
    """
    if (experiment is None) == (run_dir is None):
        raise ValueError("pass exactly one of `experiment` or `run_dir`")
    if experiment is not None:
        ae_dict = experiment_autoencoder_config(experiment)
        ckpt_path = ckpt or str(released_checkpoint(experiment))
    else:
        cfg = OmegaConf.load(Path(run_dir) / ".hydra" / "config.yaml")
        ae_dict = OmegaConf.to_container(cfg.model_wrapper.autoencoder, resolve=True)
        ckpt_path = ckpt or str(Path(run_dir) / "checkpoints" / "last.ckpt")
    ae_cfg = _autoencoder_registry.build_config_from_dict(ae_dict)
    ae = get_autoencoder(ae_cfg, 3).to(device).eval()

    sd = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    ae_sd = {k[len("autoencoder."):]: v for k, v in sd.items() if k.startswith("autoencoder.")}
    missing, unexpected = ae.load_state_dict(ae_sd, strict=False)
    non_vjepa_missing = [m for m in missing if not m.startswith("vjepa_encoder.")]
    assert not non_vjepa_missing, f"unexpected missing weights: {non_vjepa_missing[:10]}"
    return ae, ae_cfg


@dataclass
class VideoTokens:
    z_list: List[Tensor]         # per clip (K, 64)
    centroid_list: List[Tensor]  # per clip (K, 2) normalized (y, x)
    valid_list: List[Tensor]     # per clip (K,) bool
    clip_starts: List[int]       # global start frame of each clip
    clip_valid: List[int]        # number of valid (non-padded) frames in each clip
    local_maps: List[Tensor]     # per clip (valid, es, es) long, clip-local token ids
    K: int
    eval_size: int
    n_frames: int


@torch.no_grad()
def _encode_clip_kmeans(ae, x: Tensor, eval_size: int):
    """K-means seeding masks: token id per patch from k-means on frozen V-JEPA2.

    Returns z (K,64) and a per-frame token-id map (frame_num, es, es). The k-means
    assignment is only defined on the Tp x Hp x Wp patch grid, so each temporal
    slab is broadcast to its `frames_per_slab` frames.
    """
    frame_num, Tp = ae.frame_num, ae.vjepa_token_t
    patch_tokens = ae._encode_with_vjepa(x)
    _, one_hot, _ = ae._kmeans_with_assignments(patch_tokens, kmeans_deterministic=True)
    enc = ae.encode(x, deterministic=True, normalize=False, kmeans_deterministic=True)
    z = enc.latent[0].float().cpu()
    tmap = one_hot[0].argmax(-1).reshape(Tp, ae.vjepa_token_h, ae.vjepa_token_w).float()  # (Tp,Hp,Wp)
    tmap_es = F.interpolate(tmap[:, None], size=(eval_size, eval_size), mode="nearest")[:, 0].long()  # (Tp,es,es)
    slab_of_frame = [f // (frame_num // Tp) for f in range(frame_num)]
    return z, tmap_es[slab_of_frame].cpu()                     # (frame_num, es, es)


@torch.no_grad()
def _encode_clip_ablation(ae, x: Tensor, eval_size: int, decode_chunk: int = 14):
    """Ablation-ownership masks: the codebase's canonical token->pixel attribution.

    Each pixel (per frame, full res) is owned by the token whose removal changes
    the reconstruction most (argmax per-pixel L2 over one-token-zeroed decodes).
    This reflects the tokens AFTER the encoder/decoder transform them, unlike the
    raw k-means seeding assignment. Returns z (K,64) and (frame_num, es, es).
    """
    enc = ae.encode(x, deterministic=True, normalize=False, kmeans_deterministic=True)
    latent = enc.latent                                        # (1, K, D)
    z = latent[0].float().cpu()
    K = latent.shape[1]
    full = ae.decode(EncoderOutput(latent=latent, latent_dist=None))  # (1,3,F,H,W)

    errs = []
    for lo in range(0, K, decode_chunk):
        hi = min(lo + decode_chunk, K)
        m = hi - lo
        lat = latent.expand(m, K, latent.shape[2]).clone()     # (m, K, D)
        for j in range(m):
            lat[j, lo + j] = 0.0
        dec = ae.decode(EncoderOutput(latent=lat, latent_dist=None))  # (m,3,F,H,W)
        errs.append(torch.linalg.norm(dec - full, dim=1))      # (m, F, H, W)  L2 over channels
    l2 = torch.cat(errs, dim=0)                                # (K, F, H, W)
    ownership = l2.argmax(0)                                   # (F, H, W) token id per pixel
    own_es = F.interpolate(ownership[:, None].float(), size=(eval_size, eval_size), mode="nearest")[:, 0].long()
    return z, own_es.cpu()                                     # (frame_num, es, es)


@torch.no_grad()
def extract_video(
    ae,
    rgb: Tensor,
    eval_size: int,
    device: str = "cuda",
    mask_source: str = "ablation",
    decode_chunk: int = 14,
) -> VideoTokens:
    """Tile `rgb` (3,T,H,W) in [-1,1] into 4-frame clips and tokenise each.

    mask_source: "ablation" (canonical ownership; reflects transformed tokens) or
                 "kmeans" (raw seeding assignment; faster, patch-grid resolution).
    """
    frame_num = ae.frame_num
    K = ae.bottleneck_token_num
    T = rgb.shape[1]

    # spatial coordinate grids for centroid computation (normalized to [0,1])
    yy = torch.arange(eval_size).view(eval_size, 1).expand(eval_size, eval_size).reshape(-1).float()
    xx = torch.arange(eval_size).view(1, eval_size).expand(eval_size, eval_size).reshape(-1).float()

    out = VideoTokens([], [], [], [], [], [], K, eval_size, T)

    for start in range(0, T, frame_num):
        valid = min(frame_num, T - start)
        clip = rgb[:, start:start + valid]                      # (3, valid, H, W)
        if valid < frame_num:                                   # pad by repeating last frame
            pad = clip[:, -1:].repeat(1, frame_num - valid, 1, 1)
            clip = torch.cat([clip, pad], dim=1)
        x = clip.unsqueeze(0).to(device)                        # (1,3,4,H,W)

        if mask_source == "ablation":
            z, clip_frames = _encode_clip_ablation(ae, x, eval_size, decode_chunk)
        elif mask_source == "kmeans":
            z, clip_frames = _encode_clip_kmeans(ae, x, eval_size)
        else:
            raise ValueError(f"unknown mask_source {mask_source}")
        local_map = clip_frames[:valid]                         # (valid, es, es)

        # centroids + validity over valid frames
        flat = local_map.reshape(-1)                            # (valid*es*es,)
        yflat = yy.repeat(valid)
        xflat = xx.repeat(valid)
        cnt = torch.bincount(flat, minlength=K).float()         # (K,)
        sy = torch.bincount(flat, weights=yflat, minlength=K)
        sx = torch.bincount(flat, weights=xflat, minlength=K)
        valid_tok = cnt > 0
        cen = torch.zeros(K, 2)
        cen[valid_tok, 0] = (sy[valid_tok] / cnt[valid_tok]) / eval_size
        cen[valid_tok, 1] = (sx[valid_tok] / cnt[valid_tok]) / eval_size

        out.z_list.append(z)
        out.centroid_list.append(cen)
        out.valid_list.append(valid_tok)
        out.clip_starts.append(start)
        out.clip_valid.append(valid)
        out.local_maps.append(local_map)

    return out
