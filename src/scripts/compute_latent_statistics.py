from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import hydra
import numpy as np
import torch
from einops import rearrange
from lightning.fabric.plugins.environments.slurm import SLURMEnvironment
from lightning.pytorch import LightningDataModule, LightningModule, Trainer, seed_everything
from omegaconf import DictConfig

from src.env import DEBUG
from torch.utils.data import DataLoader, Subset

if DEBUG:
    from jaxtyping import install_import_hook

    torch.set_printoptions(threshold=8, edgeitems=2)

    import_context_manager = install_import_hook(
        ("src",),
        "beartype.beartype",
    )
else:
    import_context_manager = nullcontext()

with import_context_manager:
    from src.config import experiment_autoencoder_config, load_typed_config, released_checkpoint
    from src.data_wrapper.data_wrapper import DataLoaderStageCfg
    from src.data_wrapper.dataset import Dataset, DatasetCfg, get_dataset
    from src.model_wrapper.autoencoder import (
        Autoencoder,
        AutoencoderCfg,
        get_autoencoder,
    )
    from src.type_extensions import ConditioningCfg, Modality


@dataclass(kw_only=True)
class AutoencoderEncodeCfg:
    """Configuration for autoencoder to encode videos."""
    # Tokenizer training experiment, e.g. autoencoder/vae_16x128x128/<config>: the
    # architecture comes from config/experiment/<experiment>.yaml and the checkpoint
    # defaults to the path returned by released_checkpoint(experiment).
    experiment: Optional[str] = None
    # Path to the autoencoder checkpoint. Without `experiment`, its training run's
    # .hydra/config.yaml (two levels up) gives the architecture.
    checkpoint: Optional[str] = None
    # Last resort without `experiment` or a run config: config/model_wrapper/autoencoder/<name>.yaml
    name: Optional[str] = None


@dataclass(kw_only=True)
class DataWrapperCfg:
    modalities: list[Modality]
    dataset: DatasetCfg
    data_loader: DataLoaderStageCfg
    num_global_workers: int = 1
    global_worker_index: int = 0
    # Seed for the deterministic global shuffle applied before capping at
    # max_batches. The K600 train.csv is class-ordered, so an unshuffled run
    # only covers the first few classes; shuffling makes the sample
    # class-representative while staying reproducible across runs.
    shuffle_seed: int = 42


class DataWrapper(LightningDataModule):
    dataset: Dataset

    def __init__(self, cfg: DataWrapperCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.dataset = get_dataset(
            cfg.dataset,
            ConditioningCfg(),
            cfg.modalities,
            "train",
        )

    def test_dataloader(self):
        # Deterministically shuffle the global index order before optional
        # worker-sharding / max_batches capping. The K600 annotations are
        # class-ordered, so iterating in file order would bias a capped run to
        # the first few classes. A fixed seed keeps the sample reproducible.
        rng = np.random.default_rng(self.cfg.shuffle_seed)
        order = rng.permutation(len(self.dataset))

        if self.cfg.num_global_workers > 1:
            chunks = np.array_split(order, self.cfg.num_global_workers)
            indices = chunks[self.cfg.global_worker_index].tolist()
        else:
            indices = order.tolist()

        # Subset already carries the shuffled order, so the DataLoader iterates
        # it as-is (shuffle=False) and stays deterministic.
        dataset = Subset(self.dataset, indices)

        return DataLoader(
            dataset,
            self.cfg.data_loader.batch_size,
            shuffle=False,
            num_workers=self.cfg.data_loader.num_workers,
            persistent_workers=self.cfg.data_loader.persistent_workers,
            pin_memory=self.cfg.data_loader.pin_memory,
            prefetch_factor=self.cfg.data_loader.prefetch_factor,
        )

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        if self.trainer is None:
            raise ValueError("Trainer not set yet")
        batch = self.dataset.apply_batch_shim(batch)
        return batch


@dataclass(kw_only=True)
class RootCfg(DataWrapperCfg):
    output_path: Path
    max_batches: int = -1
    progress_log_interval: int = 100
    autoencoder: AutoencoderEncodeCfg = field(default_factory=AutoencoderEncodeCfg)


class VideoLatentStatisticsComputer(LightningModule):
    """
    Computes latent statistics by encoding raw videos through an autoencoder.
    Accumulates channel-wise mean, std, min, and max over the full dataset.
    """

    def __init__(
        self,
        cfg: RootCfg,
        autoencoder: Autoencoder,
        output_path: Path,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.autoencoder = autoencoder
        self.output_path = output_path

        # Running statistics accumulators
        self.sum = None
        self.sum_sq = None
        self.count = 0
        self.min_val = None
        self.max_val = None
        self.batch_count = 0

    def _update_stats(self, latents: torch.Tensor):
        """Update running statistics with a batch of latents [batch, num_tokens, d_latent]."""
        pixels = rearrange(latents, "b n d -> (b n) d").double()

        if self.sum is None:
            d = pixels.shape[1]
            self.sum = torch.zeros(d, dtype=torch.float64, device=pixels.device)
            self.sum_sq = torch.zeros(d, dtype=torch.float64, device=pixels.device)
            self.min_val = pixels.min(dim=0).values
            self.max_val = pixels.max(dim=0).values
        else:
            self.min_val = torch.minimum(self.min_val, pixels.min(dim=0).values)
            self.max_val = torch.maximum(self.max_val, pixels.max(dim=0).values)

        self.sum += pixels.sum(dim=0)
        self.sum_sq += (pixels ** 2).sum(dim=0)
        self.count += pixels.shape[0]

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        self.batch_count += 1

        # Encode video through autoencoder
        # Dataset returns [B, F, C, H, W], autoencoder expects [B, C, F, H, W]
        video = rearrange(batch["video"], "b f c h w -> b c f h w")
        # Use deterministic posterior mean for stable statistics (no sampling noise).
        encoder_output = self.autoencoder.encode(
            video,
            deterministic=True,
            normalize=False,
        )

        # Prefer posterior mean when available.
        if encoder_output.latent_dist is not None:
            latents = encoder_output.latent_dist.mean
        elif encoder_output.latent is not None:
            latents = encoder_output.latent
        else:
            raise ValueError("Encoder output has neither latent nor latent_dist")

        self._update_stats(latents)

        # Log progress periodically
        if self.batch_count % self.cfg.progress_log_interval == 0:
            stats = self._compute_stats()
            print(
                f"  Batch {self.batch_count}: "
                f"tokens={self.count:,}, "
                f"mean=[{stats['mean'].min():.4f}, {stats['mean'].max():.4f}], "
                f"std=[{stats['std'].min():.4f}, {stats['std'].max():.4f}]"
            )

    def _compute_stats(self) -> dict:
        """Compute current mean and std from accumulated sums."""
        mean = self.sum / self.count
        variance = (self.sum_sq / self.count) - (mean ** 2)
        variance = torch.clamp(variance, min=0.0)
        std = torch.sqrt(variance)
        return {
            "mean": mean.float().cpu().numpy(),
            "std": std.float().cpu().numpy(),
            "min": self.min_val.float().cpu().numpy(),
            "max": self.max_val.float().cpu().numpy(),
            "count": self.count,
        }

    def on_test_end(self):
        """Save statistics after processing all batches."""
        if self.count == 0:
            print("WARNING: No data was processed!")
            return

        stats = self._compute_stats()

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.output_path, **stats)

        print("\n" + "=" * 60)
        print("Latent Statistics Summary")
        print("=" * 60)
        print(f"  Total tokens processed: {stats['count']:,}")
        print(f"  Num channels: {len(stats['mean'])}")
        print(f"  Mean: {stats['mean']}")
        print(f"  Std:  {stats['std']}")
        print(f"  Mean range: [{stats['mean'].min():.6f}, {stats['mean'].max():.6f}]")
        print(f"  Std range:  [{stats['std'].min():.6f}, {stats['std'].max():.6f}]")
        print(f"  Min range:  [{stats['min'].min():.6f}, {stats['min'].max():.6f}]")
        print(f"  Max range:  [{stats['max'].min():.6f}, {stats['max'].max():.6f}]")
        print(f"  Mean magnitude: {np.abs(stats['mean']).mean():.6f}")
        print(f"  Std magnitude:  {stats['std'].mean():.6f}")

        mean_mag = np.abs(stats["mean"]).mean()
        std_mag = stats["std"].mean()
        if mean_mag > 0.5:
            print(f"\n  WARNING: Mean magnitude ({mean_mag:.3f}) is high - normalization recommended")
        if std_mag > 3.0 or std_mag < 0.3:
            print(f"\n  WARNING: Std magnitude ({std_mag:.3f}) is {'high' if std_mag > 3.0 else 'low'}")
        if stats["std"].max() / (stats["std"].min() + 1e-8) > 10:
            print(f"\n  WARNING: Large std variation across channels "
                  f"(ratio: {stats['std'].max() / stats['std'].min():.2f})")

        print(f"\n  Saved to: {self.output_path}")
        print("=" * 60)


def resolve_autoencoder_cfg(
    experiment: Optional[str],
    ae_name: Optional[str],
    checkpoint_path: str,
) -> tuple[AutoencoderCfg, str, str]:
    """Resolve the autoencoder config: experiment config, else training run config, else base config."""
    from omegaconf import OmegaConf

    if experiment is not None:
        ae_cfg_raw = experiment_autoencoder_config(experiment)
        source = f"experiment config (config/experiment/{experiment}.yaml)"
    else:
        run_config_path = Path(checkpoint_path).parent.parent / ".hydra" / "config.yaml"
        if run_config_path.exists():
            run_cfg = OmegaConf.load(run_config_path)
            ae_cfg_raw = OmegaConf.to_container(run_cfg.model_wrapper.autoencoder, resolve=True)
            source = f"training run config ({run_config_path})"
        elif ae_name is not None:
            config_dir = Path(__file__).parent.parent.parent / "config"
            ae_yaml_path = config_dir / "model_wrapper" / "autoencoder" / f"{ae_name}.yaml"
            if not ae_yaml_path.exists():
                raise FileNotFoundError(f"Autoencoder config not found: {ae_yaml_path}")
            ae_cfg_raw = OmegaConf.to_container(OmegaConf.load(ae_yaml_path), resolve=True)
            source = f"base autoencoder config ({ae_yaml_path})"
        else:
            raise ValueError(
                "Set autoencoder.experiment (e.g. autoencoder/vae_16x128x128/<config>), or point "
                "autoencoder.checkpoint into a training run directory that has .hydra/config.yaml."
            )

    ae_cfg = load_typed_config(OmegaConf.create(ae_cfg_raw), AutoencoderCfg)
    resolved_ae_name = ae_cfg_raw.get("name", ae_name)
    if ae_name is not None and resolved_ae_name is not None and ae_name != resolved_ae_name:
        print(f"NOTE: autoencoder.name '{ae_name}' ignored; {source} says '{resolved_ae_name}'.")
    return ae_cfg, resolved_ae_name or "<unknown>", source


def load_autoencoder_from_checkpoint(
    ae_cfg: AutoencoderCfg,
    checkpoint_path: str,
    device: str = "cpu",
) -> Autoencoder:
    """Load an autoencoder from a resolved config and checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Build autoencoder (d_in=3 for RGB video)
    autoencoder = get_autoencoder(ae_cfg, d_in=3)

    print(f"Loading autoencoder checkpoint from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)

    # Extract autoencoder state dict from the full model checkpoint
    state_dict = checkpoint.get("state_dict", checkpoint)
    ae_state_dict = {}
    for key, value in state_dict.items():
        # Handle keys like "autoencoder.xxx" from AutoencoderModelWrapper checkpoints
        if key.startswith("autoencoder."):
            ae_state_dict[key[len("autoencoder."):]] = value

    if not ae_state_dict:
        ae_state_dict = state_dict

    load_result = autoencoder.load_state_dict(ae_state_dict, strict=False)
    missing_keys = load_result.missing_keys
    unexpected_keys = load_result.unexpected_keys

    if missing_keys or unexpected_keys:
        print(
            "WARNING: checkpoint/model mismatch detected: "
            f"{len(missing_keys)} missing keys, {len(unexpected_keys)} unexpected keys."
        )
        if missing_keys:
            print(f"  Missing key sample: {missing_keys[:10]}")
        if unexpected_keys:
            print(f"  Unexpected key sample: {unexpected_keys[:10]}")

    autoencoder.eval()
    print("Autoencoder checkpoint loaded successfully")

    return autoencoder


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="compute_latent_statistics",
)
def compute_statistics(cfg_dict: DictConfig):
    """Main entry point for latent statistics computation."""
    cfg = load_typed_config(cfg_dict, RootCfg)
    # Also seed training-clip offsets, workers and k-means initialization.
    seed_everything(cfg.shuffle_seed, workers=True)
    assert cfg.global_worker_index < cfg.num_global_workers
    if cfg.autoencoder.checkpoint is None and cfg.autoencoder.experiment is not None:
        cfg.autoencoder.checkpoint = str(released_checkpoint(cfg.autoencoder.experiment))
    assert cfg.autoencoder.checkpoint is not None, \
        "set autoencoder.experiment (released checkpoint) or autoencoder.checkpoint"
    if not Path(cfg.autoencoder.checkpoint).exists():
        raise FileNotFoundError(f"Checkpoint not found: {cfg.autoencoder.checkpoint}")
    assert cfg.output_path is not None, \
        "output_path must be set (e.g., output_path=/path/to/latent_stats.npz)"

    resolved_ae_cfg, resolved_ae_name, resolved_ae_cfg_source = resolve_autoencoder_cfg(
        cfg.autoencoder.experiment,
        cfg.autoencoder.name,
        cfg.autoencoder.checkpoint,
    )

    print("=" * 60)
    print("Computing Latent Statistics")
    print("=" * 60)
    print(f"  Autoencoder: {resolved_ae_name}")
    print(f"  AE config:   {resolved_ae_cfg_source}")
    print(f"  Checkpoint:  {cfg.autoencoder.checkpoint}")
    print(f"  Dataset cfg: {cfg.dataset.__class__.__name__.removesuffix('Cfg')}")
    if cfg.dataset.__class__.__name__ == "VideoDatasetCfg":
        print(f"  Datasets:    {cfg.dataset.datasets}")
    print(f"  Max batches: {'all' if cfg.max_batches < 0 else cfg.max_batches}")
    print(f"  Output:      {cfg.output_path}")
    print("=" * 60)

    plugins = []
    if SLURMEnvironment.detect():
        plugins.append(SLURMEnvironment(auto_requeue=False))

    # Load autoencoder from checkpoint
    autoencoder = load_autoencoder_from_checkpoint(
        resolved_ae_cfg,
        cfg.autoencoder.checkpoint,
    )

    # Build data wrapper
    data_wrapper = DataWrapper(cfg)

    # Build statistics computer
    computer = VideoLatentStatisticsComputer(
        cfg,
        autoencoder,
        cfg.output_path,
    )

    # Run. Cap the test loop at max_batches via the Trainer so iteration
    # actually stops (returning early from test_step would keep the DataLoader
    # scanning the whole dataset). limit_test_batches=1.0 means "all batches".
    trainer = Trainer(
        max_epochs=1,
        accelerator="gpu",
        devices=1,  # Each process has its own local accumulators and writes one file.
        logger=False,
        plugins=plugins,
        limit_test_batches=cfg.max_batches if cfg.max_batches > 0 else 1.0,
    )
    trainer.test(computer, datamodule=data_wrapper)


if __name__ == "__main__":
    compute_statistics()
