"""Generate the TrackTok examples on the project page without running FVD."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from PIL import Image, ImageDraw, ImageFont
from triton.language.extra.cuda import libdevice
from triton.language.random import philox

from src.config import compose_experiment, load_typed_config
from src.data_wrapper.dataset.video_utils import VideoTransform, read_video_with_retry
from src.misc.image_io import write_video
from src.misc.tensor import batched_seeded_randn
from src.model_wrapper import DenoiserModelWrapper
from src.runner import RunnerCfg
from src.sampler import get_sampler
from src.type_extensions import VideoPreprocessingFPS


# Fig. 5. Each column used different UCF training video indices as noise seeds.
# Keep the indices explicit so the examples don't depend on CSV order or a loader.
CLASSES = (("WritingOnBoard", 99), ("Typing", 94), ("Surfing", 87), ("PushUps", 71), ("PullUps", 69))
CLASS_SEEDS = {
    256: (9358, 8914, 8276, 6817, 6667),
    128: (9438, 8929, 8317, 6847, 6672),
    32: (9408, 8949, 8296, 6819, 6634),
}

# Figs. 6 and E10. Each of the two original runs started at seed 0.
# (run size, zero-based row in that run, position in the seed-42 K600 list,
#  validation video stem, zero-based start frame). The first two are Fig. 6.
PREDICTIONS = (
    (100, 3, 46, "8ZcfHAk5GZo_000143_000153", 272),
    (100, 97, 992, "EaTJu3YFmcM_000000_000010", 176),
    (100, 20, 191, "_FPgOHUU-04_000002_000012", 112),
    (100, 27, 280, "Eyg9t7keyxs_000022_000032", 112),
    (100, 36, 340, "wzQCOo8Ll3A_000043_000053", 96),
    (100, 91, 960, "bAx4K1SR3gs_000060_000070", 80),
    (100, 93, 974, "tvGgWlJTaGA_000057_000067", 144),
    (100, 95, 978, "cBLmLo4LtoI_000080_000090", 224),
    (200, 29, 577, "sVuY6_AQ9wY_000000_000010", 144),
    (200, 49, 862, "wdEr6wHm11M_000059_000069", 160),
    (200, 77, 1255, "GEVJylGRx4s_000073_000083", 96),
    (200, 79, 1267, "hJ7OwZwaMVA_000005_000015", 176),
    (200, 103, 1401, "aHi0PTAmxAo_000111_000121", 256),
)
FP_SEED = 0
FP_BATCH = 8
# CUDA Philox increments measured between original batches: initial noise,
# 32 k-means draws and 50 sampler steps, each advancing the offset by four.
FP_STRIDE = 4 * (1 + 32 + 50)


@triton.jit
def _h100_noise(output, seed: tl.constexpr, offset):
    # The H100 launch used one Philox sequence per element (seed 0).
    # torch.randn on a smaller GPU reuses threads for the tail of this batch.
    # Recreate the first normal from each sequence with cuRAND's Box-Muller transform.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    zero = tl.full((256,), 0, tl.int32)
    x, y, _, _ = philox(seed, zero + offset // 4, zero, i, zero)
    u = tl.fma(x.to(tl.float32), 2.0**-32, 2.0**-33)
    v = tl.fma(y.to(tl.float32), 6.2831855 * 2.0**-32, 6.2831855 * 2.0**-33)
    z = libdevice.sqrt_rn(-2.0 * libdevice.log(u)) * libdevice.fast_sinf(v)
    tl.store(output + i, z)


def load_model(tokens, fp=False):
    group = "denoiser_fp" if fp else "denoiser"
    dim = 64 if tokens == 256 else 128
    name = f"ae_vjepa2_1_pe_shared_identity_{tokens}_dim{dim}_multi_query_K32_lightningdit_xl"
    experiment = f"evaluation/{group}/vae_16x128x128/{name}" + ("_fp" if fp else "")
    cfg = load_typed_config(compose_experiment(experiment), RunnerCfg)
    torch.manual_seed(FP_SEED if fp else cfg.seed)
    torch.set_float32_matmul_precision(cfg.torch.float32_matmul_precision)
    model = DenoiserModelWrapper(cfg.model_wrapper, {"video": 3}, cfg.torch)
    model.configure_model()
    checkpoint = torch.load(cfg.checkpointing.load, map_location="cpu", mmap=True, weights_only=True)
    model.on_load_checkpoint(checkpoint)
    missing, extra = model.load_state_dict(checkpoint["state_dict"], strict=False)
    missing = [k for k in missing if not k.startswith("autoencoder.")]
    if missing or extra:
        raise RuntimeError(f"DiT checkpoint mismatch. Missing {missing}, unexpected {extra}")
    sampler = cfg.data_wrapper.tests["sampling"].samplers["fixed_50"]
    # Figure settings are local to this sampler. FP evaluation uses no guidance.
    sampler.label_cfg_scheduler.scale = 3.0
    sampler.label_cfg_scheduler.t_start = 0.9 if fp else 1.0
    return model.cuda().eval(), get_sampler(sampler)


@torch.no_grad()
def sample(model, sampler, *, labels=None, seeds=None, context=None, offset=0):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if context is None:
            z = batched_seeded_randn(
                (len(labels), model.cfg.num_tokens, model.d_data),
                dtype=torch.float32,
                device=labels.device,
                seed=seeds,
            )
            t = torch.ones(len(labels), device=z.device)
            condition = labels
        else:
            z = torch.empty(len(context), model.cfg.num_tokens, model.d_data, device=context.device)
            # For these checkpoints every slot contains 128 × 128 float values.
            _h100_noise[(z.numel() // 256,)](z, FP_SEED, offset)
            t = torch.ones(len(context), device=z.device)
            condition = model.encode_condition(context)
        fps = torch.full_like(t, float(VideoPreprocessingFPS))
        for output in sampler(model, z, t, fps, condition, return_zt=False):
            if output["is_last_step"]:
                rgb = output["z_t"].float().permute(0, 2, 3, 4, 1)
                pixels = ((rgb + 1) / 2).clamp(0, 1).cpu().numpy() * 255
                # The UCF videos were cast directly, the K600 dumps were rounded.
                return (pixels if context is None else pixels.round()).astype(np.uint8)
    raise RuntimeError("Sampler did not return a final video")


def save(path, video):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_video(str(path), video, fps=8)
    print(path, flush=True)


def grid(path, rows, columns=(), labels=(), hold=False):
    """Render the page order with optional column and row labels."""
    gap, tile = 4, 128
    top, left = (28 if columns else 0), (146 if labels else 0)
    width = left + len(rows[0]) * (tile + gap) - gap
    height = top + len(rows) * (tile + gap) - gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for i, label in enumerate(columns):
        draw.text(
            (left + i * (tile + gap) + tile // 2, top // 2),
            label,
            fill="#0b6591",
            font=font,
            anchor="mm",
        )
    for j, label in enumerate(labels):
        draw.text(
            (left - 8, top + j * (tile + gap) + tile // 2), label, fill="black", font=font, anchor="rm"
        )
    frames = np.repeat(np.asarray(canvas)[None], 16, axis=0)
    for j, row in enumerate(rows):
        for i, clip in enumerate(row):
            x, y = left + i * (tile + gap), top + j * (tile + gap)
            frames[:, y : y + tile, x : x + tile] = clip
    if hold:
        frames = np.concatenate([frames, np.repeat(frames[-1:], 4, axis=0)])
    save(path, frames)


def generation(out, budgets):
    labels = torch.tensor([label for _, label in CLASSES], device="cuda")
    columns = []
    for tokens in budgets:
        model, sampler = load_model(tokens)
        seeds = torch.tensor(CLASS_SEEDS[tokens], device="cuda")
        clips = sample(model, sampler, labels=labels, seeds=seeds)
        del model, sampler
        for (name, _), seed, clip in zip(CLASSES, CLASS_SEEDS[tokens], clips, strict=True):
            save(out / "ucf101" / str(tokens) / f"{name}_seed{seed}.mp4", clip)
        columns.append(clips)
    suffix = f"_{budgets[0]}" if len(budgets) == 1 else ""
    grid(
        out / f"ucf101_generation{suffix}.mp4",
        list(zip(*columns)),
        [f"TrackTok · {n}" for n in budgets],
        [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name) for name, _ in CLASSES],
    )


def read_context(path, start):
    if not path.is_file():
        raise FileNotFoundError(f"Missing K600 validation clip {path}. Check --k600-dir.")
    reader = read_video_with_retry(str(path))
    video = reader.get_batch(range(start, start + 5)).permute(3, 0, 1, 2).float() / 255
    # Match the uint8 round trip in the figure inputs before normalization.
    frames = VideoTransform(crop_size=128, eval_tfm=True)(video)
    return (frames * 255).round().byte().permute(1, 2, 3, 0)


def frame_prediction(out, k600_dir):
    inputs, batches, predictions = {}, defaultdict(list), {}
    for size, index, pos, stem, start in PREDICTIONS:
        inputs[pos] = read_context(k600_dir / f"{stem}.mp4", start)
        batch, slot = divmod(index, FP_BATCH)
        batches[size, batch].append((slot, pos))

    model, sampler = load_model(128, fp=True)
    for (size, batch), slots in batches.items():
        # Keep the original batch shape and slots for both CUDA noise and k-means.
        # Rows are independent, so unused slots need no other dataset videos.
        count = min(FP_BATCH, size - batch * FP_BATCH)
        # encode_condition uses the clip length to extend the last input frame.
        context = torch.zeros(count, 16, 128, 128, 3, dtype=torch.uint8)
        for slot, pos in slots:
            context[slot, :5] = inputs[pos]
        x = context.cuda().float().div(255).mul(2).sub(1).permute(0, 1, 4, 2, 3)
        rng = torch.Generator(device="cuda").manual_seed(FP_SEED)
        offset = batch * FP_STRIDE
        rng.set_offset(offset + 4)  # k-means follows the initial noise draw
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.set_rng_state(rng.get_state())
            clips = sample(model, sampler, context=x, offset=offset)
        for slot, pos in slots:
            predictions[pos] = clips[slot]
            save(out / "k600" / f"pos{pos}.mp4", clips[slot])

    rows = [
        (np.concatenate([x.numpy(), np.repeat(x[-1:].numpy(), 11, axis=0)]), predictions[pos])
        for pos, x in inputs.items()
    ]
    grid(out / "k600_frame_prediction.mp4", rows[:2], ["Input (5 frames)", "TrackTok"], hold=True)
    grid(
        out / "fp_gallery.mp4", list(zip(*rows[2:])), labels=["Input (5 frames)", "TrackTok"], hold=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["generation", "frame_prediction", "all"], nargs="?", default="all"
    )
    parser.add_argument(
        "--tokens",
        type=int,
        choices=tuple(CLASS_SEEDS),
        help="Render just this class-conditional column (default: all three).",
    )
    parser.add_argument("--k600-dir", type=Path, default=Path("data/kinetics-dataset/k600/val"))
    parser.add_argument("--output", type=Path, default=Path("outputs/project_examples"))
    args = parser.parse_args()
    if args.tokens and args.task != "generation":
        parser.error("--tokens applies only to generation. Frame prediction always uses 128 tokens.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("The project examples require CUDA with bfloat16 support.")
    if args.task in ("generation", "all"):
        generation(args.output, [args.tokens] if args.tokens else list(CLASS_SEEDS))
    if args.task in ("frame_prediction", "all"):
        frame_prediction(args.output, args.k600_dir)


if __name__ == "__main__":
    main()
