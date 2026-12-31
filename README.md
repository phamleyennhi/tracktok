# TrackTok

Official implementation of **"TrackTok: Semantically Persistent Tokens for Latent Video Generation"** (NeurIPS 2026).

Nhi Pham\*, Christopher Wewer\*, Bernt Schiele, Jonas Fischer†, Jan Eric Lenssen†
Max Planck Institute for Informatics, Saarland Informatics Campus

[[Paper]](https://arxiv.org/abs/2610.33857) [[Project page]](https://phamleyennhi.github.io/tracktok)

TrackTok is a 1D video tokenizer. It clusters frozen V-JEPA 2.1 features with k-means and pools
each cluster into a small set of latent tokens with *cluster queries*. The resulting tokens are
object-aligned and persist over time. A LightningDiT-XL trained on these tokens stays competitive
down to 32 tokens per 16×128×128 clip.

This repository includes training and evaluation code for the tokenizers, class-conditional
generation, frame prediction, YouTube-VIS object discovery and tracking, and token impact
visualization. See [Checkpoints](#checkpoints) for the model files required for evaluation.

## Installation

```bash
git clone https://github.com/phamleyennhi/tracktok.git && cd tracktok
bash install_env.sh            # conda env "tracktok": Python 3.13, PyTorch 2.6.0 + CUDA 12.4
source activate_env.sh
```

`install_env.sh --help` lists the options (environment name, CUDA / PyTorch version,
conda / mamba / micromamba). The code was tested with the versions pinned in `requirements.txt`.

Pretrained backbones are downloaded with `torch.hub` on first use:

- V-JEPA 2.1 comes from [`phamleyennhi/vjepa2`](https://github.com/phamleyennhi/vjepa2), a fork of
  `facebookresearch/vjepa2` whose only change is that the weight URL points to the public download
  server.
- DINOv2-S (discriminator) comes from `facebookresearch/dinov2`.

Set `TORCH_HOME` to put the hub cache on a disk with enough space.

FVD uses the I3D detector of StyleGAN-V. Place it at `metadata/checkpoints/i3d_torchscript.pt`:

```bash
mkdir -p metadata/checkpoints
wget -O metadata/checkpoints/i3d_torchscript.pt 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1'
```

## Data

The repository includes the UCF-101 and Kinetics-600 train and validation splits in
[`data/metadata/`](data/metadata/). The lists come from [LARP](https://github.com/hywang66/LARP/tree/main/data/metadata)
and include its [license](data/metadata/LICENSE). Supply the videos separately. You can symlink
the video directories under `data/`.

```
data/
├── metadata/
│   ├── ucf101_{train,val}.csv
│   └── k600_{train,val}.csv
├── ucf101-dataset/
│   ├── UCF-101/<class>/<video>.avi
│   └── annotations/{train,val}.csv
├── kinetics-dataset/k600/
│   ├── {train,val}/<video>.mp4
│   └── annotations/{train,val}.csv
└── YTVIS2021/
    ├── train/{JPEGImages,instances.json}              # official YouTube-VIS 2021 train split
    └── ytvis2021/ytvis-{train,validation}-*.tar       # SlotContrast shards (tracking evaluation)
```

- **UCF-101 and Kinetics-600.** Run this from the repository root to generate the
  `annotations/{train,val}.csv` files for both datasets.

  ```bash
  python scripts/prepare_annotations.py
  ```

  The script rewrites video paths to match the layout above. Keep the rows and their order
  unchanged to reproduce the FVD clip selections.

  The original Kinetics-600 lists share 12,261 clip filenames (video ID and time range)
  between training and validation. The validation list covers 599 of the 600 classes.
- **YouTube-VIS 2021.**
  - The tokenizer trains on the original frames of the official train split.
  - Following [SlotContrast](https://github.com/martius-lab/slotcontrast), we hold out the last 210
    training videos for evaluation.
  - The tracking evaluation reads the webdataset shards written by SlotContrast's
    `data/save_ytvis2021.py`. Point `YTVIS_SHARD_DIR` (or `--shard_dir`) elsewhere if needed.

## Checkpoints

Model weights are distributed separately from the code. Place them in the folders below,
relative to the repository root. The experiment configs use these paths directly.
For a row in the table, substitute its identifier for `<id>` in
`T = ae_vjepa2_1_pe_shared_identity_<id>`.

| Tokens | Identifier for `CONFIGS` | Clusters × queries | Latent width | Tasks |
|---|---|---|---|---|
| 32 | `32_dim128_multi_query_K32` | 32 × 1 | 128 | Reconstruction, generation, frame prediction |
| 64 | `64_dim128_multi_query_K32` | 32 × 2 | 128 | Reconstruction, generation |
| 128 | `128_dim128_multi_query_K32` | 32 × 4 | 128 | Reconstruction, generation, frame prediction |
| 256 | `256_dim64_multi_query_K16` | 16 × 16 | 64 | Reconstruction, generation, additional frame predictor |
| 512 | `512_dim32_multi_query_K8` | 8 × 64 | 32 | Reconstruction, generation |
| 1024 | `1024_dim16_multi_query_K4` | 4 × 256 | 16 | Reconstruction, generation |
| 256 (ablation) | `256_dim64_multi_query_K32` | 32 × 8 | 64 | Reconstruction, generation |

| File | Path |
|---|---|
| Video tokenizer | `checkpoints/autoencoder/ucf101_k600/T.ckpt` |
| Class-conditional DiT | `checkpoints/denoiser/T_lightningdit_xl.ckpt` |
| Frame-prediction DiT | `checkpoints/denoiser_fp/T_lightningdit_xl_fp.ckpt` |
| UCF-101 statistics | `metadata/latent_statistics/ucf101/T_ucf101.npz` |
| Kinetics-600 statistics | `metadata/latent_statistics/kinetics_600/T_k600.npz` |
| YouTube-VIS tokenizer | `checkpoints/autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28.ckpt` |

Reconstruction requires the tokenizer and the I3D detector from [Installation](#installation).
Generation also requires the corresponding DiT and the matching dataset's latent statistics.
The statistics are stored in the repository. We recomputed the 64-token statistics on
all 9,537 UCF-101 training videos using the released tokenizer and seed 42.

The release checkpoints contain model weights and step information. To resume training with
optimizer state, use a training run's `checkpoints/last.ckpt`. For tokenizer training, Lightning
counts both generator and discriminator steps. The target of 117,500 total steps corresponds
to 100,000 generator updates. The released 128-token tokenizer is from step 117,000.

## Running experiments

Every run is one experiment config under `config/experiment/`, launched with
`python -m src.main +experiment=<name>` (the path below `config/experiment/`, without `.yaml`).
Two wrappers set the mode:

| | Command | Output directory |
|---|---|---|
| Training | `./train.sh <experiment> [run_id] [overrides...]` | `outputs/<experiment>/<run_id>/` |
| Evaluation and visualization | `./test.sh <experiment> [overrides...]` | set in the experiment (`outputs/evaluation/...`, `outputs/token_vis/...`) |

| Experiments | Purpose |
|---|---|
| `autoencoder/vae_16x128x128/<cfg>`, `autoencoder/ytvis2021/<cfg>` | train a tokenizer |
| `denoiser/vae_16x128x128/<cfg>_lightningdit_xl` | train a class-conditional DiT |
| `denoiser_fp/vae_16x128x128/<cfg>_lightningdit_xl_fp` | train a frame-prediction DiT |
| `evaluation/{autoencoder,denoiser,denoiser_fp}/vae_16x128x128/...` | evaluate the released checkpoints |
| `token_vis/per_token_visualization` | token impact visualization |

Use Hydra `key=value` overrides after the experiment name. The last value wins.
Training uses all visible GPUs by default. Quantitative evaluation uses one GPU to avoid
padding the benchmark with duplicate clips.

## Training

Training runs go to `outputs/<experiment>/<run_id>`. Reusing an ID resumes from
`checkpoints/last.ckpt` when available. W&B logging is enabled by default for training in
the `tracktok` project. Append `wandb.activated=false` to disable it.

**1. Train a tokenizer** on UCF-101 and Kinetics-600 using 16-frame 128×128 clips.
Use the identifier from the [checkpoint table](#checkpoints). The 32-token recipe uses
3 GPUs × 21 clips (global batch 63). The 64-, 128- and 256-token configs use 2 × 32.
The 512- and 1024-token configs use 4 × 16.

```bash
CFG=ae_vjepa2_1_pe_shared_identity_128_dim128_multi_query_K32
./train.sh "autoencoder/vae_16x128x128/$CFG" my_run trainer.devices=2
```

**2. Compute latent statistics** for a new tokenizer. Run the following in the same shell.
The script writes per-channel means and standard deviations into `$TOK/latent_statistics`.
Set `DATASET=ucf101` for class-conditional generation or `DATASET=k600` for frame prediction.
Omit `DATASET` to compute both. The Kinetics-600 default covers 1,000 shuffled batches.

```bash
TOK="outputs/autoencoder/vae_16x128x128/$CFG/my_run"
bash scripts/compute_latent_statistics.sh "$CFG" "$TOK/checkpoints/last.ckpt"
```

**3. Train a class-conditional LightningDiT-XL** on UCF-101. The configs use 100k steps
and a global batch of 512 (4 × 128 through 256 tokens, 8 × 64 for 512 tokens).
At 1024 tokens use 200k steps and 8 × 32. The first command uses the release tokenizer.
The second uses your own run from steps 1 and 2.

```bash
./train.sh "denoiser/vae_16x128x128/${CFG}_lightningdit_xl" my_dit trainer.devices=4

./train.sh "denoiser/vae_16x128x128/${CFG}_lightningdit_xl" my_custom_dit trainer.devices=4 \
    "model_wrapper.autoencoder.checkpoint_path=$TOK/checkpoints/last.ckpt" \
    "model_wrapper.autoencoder.model.autoencoder.stats_path=$TOK/latent_statistics/${CFG}_ucf101.npz"
```

**4. Train a frame predictor** on Kinetics-600, conditioning on the first five frames.
The configs target the released 100k-step weights. Use 4 × 128 for 32 or 256 tokens
and 8 × 64 for 128 tokens. To use your own tokenizer, apply the same two overrides
as in step 3 with `${CFG}_k600.npz`.

```bash
./train.sh "denoiser_fp/vae_16x128x128/${CFG}_lightningdit_xl_fp" my_fp trainer.devices=8
```

**5. Train the YouTube-VIS tokenizer** with 28 tokens, 64 channels and 4-frame clips.

```bash
./train.sh autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28 my_ytvis_run
```

## Evaluation

### Released checkpoints

To evaluate a single model, use one identifier from the [checkpoint table](#checkpoints).
These commands evaluate the 128-token model.

```bash
CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_reconstruction.sh
CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_generation.sh
CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_frame_prediction.sh
```

Omit `CONFIGS` to run the default sweep. Reconstruction and generation cover 32, 64, 128,
256 (K16), 512 and 1024 tokens.
Frame prediction covers 32 and 128 tokens from Fig. 3
plus the 256-token K16 model. Use a quoted, space-separated list to select multiple models.
For the additional 256-token K32 ablation, use `CONFIGS=256_dim64_multi_query_K32`.

### Reconstruction on UCF-101

The original quantitative run configs used the training split for both loaders. The separate
token impact visualization used validation clips. [Appendix A.1](https://arxiv.org/html/2610.33857v4)
describes reconstruction on validation. Choose the protocol explicitly when comparing numbers.

| `SPLIT` | rFVD | PSNR, SSIM, LPIPS and MSE | Directory under `outputs/evaluation/` |
|---|---|---|---|
| `train` (default, saved runs) | train | train | `autoencoder/` |
| `val` (Appendix A.1) | val | val | `autoencoder_val/` |
| `mixed` | train | val | `autoencoder_mixed/` |

```bash
SPLIT=val CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_reconstruction.sh
SPLIT=mixed CONFIGS=128_dim128_multi_query_K32 bash scripts/eval_reconstruction.sh
```

The evaluation draws one seeded 16-frame clip per video (9,537 train or 3,783 validation
with the complete lists). The clip seed is 66667, including for 1024 tokens. The 256-token
K32 ablation uses 123. Results are saved under `vae_16x128x128/<tokenizer>/val/<timestamp>.json`.
The `val` folder names the Lightning stage. The split for each loader is recorded in
`.hydra/config.yaml`. Run `bash scripts/token_impact.sh` separately for token visualization.

PSNR defaults to the mean of per-clip PSNRs. Some earlier runs pooled MSE within a batch
before converting to PSNR. To use that aggregation, append
`+data_wrapper.validations.reconstruction.metrics.psnr.per_sample=false` and match the original
batch size with `data_wrapper.data_loader.val.batch_size=32`. This can require additional GPU memory.

### Generation and frame prediction

- **UCF-101 gFVD** uses 10,000 generated clips and 10,000 non-overlapping 16-frame training
  chunks at 128×128, 50 Euler steps and guidance scale 3.0 starting at t = 1.0.
  Training previews use 256 samples and start guidance at t = 0.9.
- **Kinetics-600 frame-prediction FVD** uses 50,000 validation chunks, 5 conditioning
  frames, 50 steps and no guidance. It scores full 16-frame clips at 64×64.
- Both benchmarks use global seed 66667 and subset seed 66668, the effective first draw
  of the original sampler. The batch size defaults to 8. Override it with
  `data_wrapper.data_loader.test.batch_size=4` for less GPU memory. Changing the batch size
  can change the sampled videos.
- Results go to `outputs/evaluation/denoiser/vae_16x128x128/<tokenizer>/test/<timestamp>.json`
  or the corresponding `denoiser_fp` folder. Evaluation disables W&B and sample dumps.
  Append `data_wrapper.tests.sampling.save_samples=true` to save the first ten samples.

### Generate the project page examples

Run from the repository root on a CUDA GPU with bfloat16 support. The
[example script](src/scripts/project_examples.py) samples the TrackTok columns of the
[project page](https://phamleyennhi.github.io/tracktok/) directly from the released models.
It uses the Triton version installed with the Linux CUDA build of PyTorch.

```bash
python -m src.scripts.project_examples generation --tokens 128  # five UCF-101 examples
python -m src.scripts.project_examples generation               # all three TrackTok columns
python -m src.scripts.project_examples frame_prediction         # two main examples and the gallery
```

Running `python -m src.scripts.project_examples` generates both tasks. Individual MP4s and
the following grids are saved under `outputs/project_examples/`. Use `--output DIR` to change it.

| Grid | Samples |
|---|---|
| `ucf101_generation.mp4` | Fig. 5 at 256 (K32), 128 and 32 tokens. With `--tokens 128` the file is `ucf101_generation_128.mp4`. |
| `k600_frame_prediction.mp4` | Fig. 6 at 128 tokens, with the five conditioning frames on the left |
| `fp_gallery.mp4` | Fig. E10 at 128 tokens, with the inputs above the predictions |

Class generation uses the original class IDs and per-example noise seeds and needs no UCF-101
videos. Frame prediction reads 13 files from `data/kinetics-dataset/k600/val/` (override with
`--k600-dir DIR`). The script preserves the selected clips from the seed-42 list, the original
batch positions, and sampling seed 0. The figure runs used guidance scale 3.0 from t = 0.9.

These commands leave the FVD protocols above unchanged. The same seeds and inputs can produce
small differences in appearance and motion across GPU architectures, especially in the predicted frames.

### Your own checkpoints

Use a separate output directory for each run. These examples reuse the training run IDs above.

```bash
CFG=ae_vjepa2_1_pe_shared_identity_128_dim128_multi_query_K32
TOK="outputs/autoencoder/vae_16x128x128/$CFG/my_run"
DIT="denoiser/vae_16x128x128/${CFG}_lightningdit_xl"

./test.sh "evaluation/autoencoder/vae_16x128x128/$CFG" \
    "checkpointing.load=$TOK/checkpoints/last.ckpt" \
    hydra.run.dir=outputs/evaluation/my_tokenizer

./test.sh "evaluation/$DIT" \
    "checkpointing.load=outputs/$DIT/my_custom_dit/checkpoints/last.ckpt" \
    "model_wrapper.autoencoder.checkpoint_path=$TOK/checkpoints/last.ckpt" \
    "model_wrapper.autoencoder.model.autoencoder.stats_path=$TOK/latent_statistics/${CFG}_ucf101.npz" \
    hydra.run.dir=outputs/evaluation/my_custom_dit

CKPT=outputs/autoencoder/ytvis2021/ae_vjepa2_1_28_dim64_K28/my_ytvis_run/checkpoints/last.ckpt \
OUT=outputs/evaluation/token_tracking/my_run.json bash scripts/token_tracking_val.sh
```

### Object discovery and tracking on YouTube-VIS

Run `bash scripts/token_tracking_val.sh` for the released tokenizer. It writes metrics to
`outputs/evaluation/token_tracking/ours.json`.

Token masks come from single-token ablation (per-pixel arg-max of the reconstruction error). Tokens
of consecutive 4-frame clips are linked by cosine similarity of their bottleneck embeddings, and
the resulting tracks are merged into objects. The script reports:

- token purity;
- per-frame FG-ARI and mBO;
- whole-video FG-ARI, mBO and J&F

on the 210 held-out videos at 518 px (about 1 h on one GPU). The linking and merge settings in
`scripts/token_tracking_val.sh` are the ones selected on the training split (paper App. B.2,
Tab. B1).

## Token impact visualization

We encode a clip once, then decode it again with one token zeroed at a time. Each pixel is
assigned to the token whose removal changes it the most. Tokens are coloured by the top three PCA
components of their latents (paper Fig. 9).

```bash
bash scripts/token_impact.sh                               # 32 / 128 / 256 tokens, 100 UCF-101 clips each
BUDGETS=128 bash scripts/token_impact.sh                   # one budget
python scripts/visualize_per_token_qualitative_grid.py     # one PNG per clip: input / reconstruction / token map
```

For every clip, `outputs/token_vis/per_token_visualization/vae_16x128x128/<cfg>/val/video_dataset/per_token_visualization/per_token_vis/<clip>/`
holds the input, reconstruction and token-map frames (`latent_pca_*`, also overlaid on the input)
and their mp4s. The grid script writes the PNGs to the sibling `qualitative_grids/` folder; pass
`--roots <per_token_vis dir>` for other outputs.

For your own tokenizer, append `checkpointing.load=<last.ckpt>` and `hydra.run.dir=<output dir>` to
`BUDGETS=<n> bash scripts/token_impact.sh`, with the budget whose architecture matches it.

The experiment is `config/experiment/token_vis/per_token_visualization.yaml`:

- `num_samples` sets how many clips are drawn, one per action class;
- `actions` restricts the draw to some classes;
- `color_mode` and `overlay_alpha` set the rendering.

With `eval_seed: 123`, the clips are the ones shown in the paper.

## Repository layout

```
config/                  Hydra configs; config/experiment/ holds one file per main-paper experiment
data/metadata/           UCF-101 and Kinetics-600 train and validation split lists
src/main.py              entry point (python -m src.main +experiment=<name>)
src/model_wrapper/       tokenizers (autoencoder/), LightningDiT denoiser, losses, discriminator
src/data_wrapper/        datasets and evaluations (reconstruction, sampling, frame prediction, token impact)
src/eval_tracking/       YouTube-VIS object discovery and tracking (extraction, linking, metrics)
src/scripts/             latent statistics, tracking evaluation, project page examples
scripts/                 data preparation, latent statistics, evaluation and token-visualization wrappers
train.sh, test.sh        training / evaluation entry points
metadata/                latent statistics of the released tokenizers
```

## Acknowledgements

This code builds on [LARP](https://github.com/hywang66/LARP) (data pipeline and transformer
encoder/decoder). The denoiser follows
[LightningDiT](https://github.com/hustvl/LightningDiT). We use features from
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) and [DINOv2](https://github.com/facebookresearch/dinov2),
and the YouTube-VIS split and metrics of [SlotContrast](https://github.com/martius-lab/slotcontrast).
The FVD detector is the one from [StyleGAN-V](https://github.com/universome/stylegan-v).

## Citation

```bibtex
@inproceedings{pham2026tracktok,
  title     = {TrackTok: Semantically Persistent Tokens for Latent Video Generation},
  author    = {Pham, Nhi and Wewer, Christopher and Schiele, Bernt and Fischer, Jonas and Lenssen, Jan Eric},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
