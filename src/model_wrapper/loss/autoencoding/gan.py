from dataclasses import dataclass
from typing import Literal

import torch
import torch.autograd as autograd
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor
from torch.nn.utils.parametrizations import spectral_norm

from src.type_extensions import DiagonalGaussian
from . import AutoencodingLoss, AutoencodingLossCfg, register_loss


# ============ Loss Functions ============
def hinge_d_loss(logits_real: Tensor, logits_fake: Tensor) -> Tensor:
    """Hinge loss for discriminator."""
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def hinge_g_loss(logits_fake: Tensor) -> Tensor:
    """Hinge loss for generator."""
    return -torch.mean(logits_fake)


def ns_d_loss(logits_real: Tensor, logits_fake: Tensor) -> Tensor:
    """Non-saturating loss for discriminator."""
    # Compute BCE in fp32 to avoid numerical issues under bf16 autocast
    logits_real, logits_fake = logits_real.float(), logits_fake.float()
    real_loss = F.binary_cross_entropy_with_logits(logits_real, torch.ones_like(logits_real))
    fake_loss = F.binary_cross_entropy_with_logits(logits_fake, torch.zeros_like(logits_fake))
    return real_loss + fake_loss


def ns_d_loss_smooth(logits_real: Tensor, logits_fake: Tensor) -> Tensor:
    """Non-saturating loss with single-sided label smoothing."""
    # Compute BCE in fp32 to avoid numerical issues under bf16 autocast
    logits_real, logits_fake = logits_real.float(), logits_fake.float()
    real_target = torch.ones_like(logits_real) - torch.randn_like(logits_real).abs() * 0.15
    real_target.clamp_min_(0.7)

    fake_target = torch.randn_like(logits_fake).abs() * 0.15
    fake_target.clamp_max_(0.3)

    real_loss = F.binary_cross_entropy_with_logits(logits_real, real_target)
    fake_loss = F.binary_cross_entropy_with_logits(logits_fake, fake_target)
    return real_loss + fake_loss


def ns_g_loss(logits_fake: Tensor) -> Tensor:
    """Non-saturating loss for generator."""
    # logsigmoid in fp32 for numerical stability
    return -torch.mean(F.logsigmoid(logits_fake.float()))


def lecam_reg(real_pred: Tensor, fake_pred: Tensor, ema_real_pred: Tensor, ema_fake_pred: Tensor) -> Tensor:
    """LeCam regularization for stable GAN training (https://arxiv.org/abs/2104.03310)."""
    lecam_loss = torch.mean(torch.pow(torch.relu(real_pred - ema_fake_pred), 2))
    lecam_loss = lecam_loss + torch.mean(torch.pow(torch.relu(ema_real_pred - fake_pred), 2))
    return lecam_loss


def r1_gradient_penalty(discriminator: nn.Module, real_video: Tensor, penalty_cost: float = 1.0):
    """R1 gradient penalty for discriminator regularization."""
    real_video = real_video.detach().clone().requires_grad_(True)
    out = discriminator(real_video)

    with torch.amp.autocast(device_type='cuda', enabled=False):
        out = out.float()
        gradients = autograd.grad(
            outputs=out,
            inputs=real_video,
            grad_outputs=torch.ones(out.size(), device=real_video.device),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]

        gradients = gradients.view(real_video.size(0), -1)
        gradient_penalty = torch.mean(torch.sum(gradients ** 2, dim=1)) * penalty_cost
    return out, gradient_penalty


def adopt_weight(weight: float, global_step: int, threshold: int = 0, value: float = 0.0) -> float:
    """Adopt weight after threshold step."""
    if global_step < threshold:
        weight = value
    return weight


def calculate_adaptive_weight(
    rec_loss: Tensor, g_loss: Tensor, last_layer: nn.Parameter,
    max_weight: float = 1e4,
) -> Tensor:
    """VQGAN-style adaptive weight: balances reconstruction vs adversarial gradients.

    Computes ||d(rec_loss)/d(last_layer)|| / ||d(g_loss)/d(last_layer)||
    so that the adversarial gradient magnitude roughly matches the
    reconstruction gradient magnitude at the decoder output.
    """
    rec_grads = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    # Cast to float32 for stable norm computation under mixed precision
    d_weight = torch.norm(rec_grads.float()) / (torch.norm(g_grads.float()) + 1e-4)
    d_weight = torch.clamp(d_weight, 0.0, max_weight).detach()
    return d_weight


def apply_spectral_norm(module: nn.Module):
    """Apply spectral normalization to conv and linear layers."""
    for name, layer in module.named_children():
        if isinstance(layer, (nn.Conv2d, nn.Conv3d, nn.Linear)):
            setattr(module, name, spectral_norm(layer))
        else:
            apply_spectral_norm(layer)


def update_lecam_ema(
    lecam_ema_real: Tensor, lecam_ema_fake: Tensor,
    real: Tensor, fake: Tensor, decay: float = 0.999,
) -> None:
    """Update LeCam EMA statistics in-place."""
    with torch.no_grad():
        real_mean = real.float().mean()
        fake_mean = fake.float().mean()
        lecam_ema_real.mul_(decay).add_(real_mean, alpha=1 - decay)
        lecam_ema_fake.mul_(decay).add_(fake_mean, alpha=1 - decay)


# ============ GAN Loss Configuration ============
@dataclass
class GANCfg(AutoencodingLossCfg):
    """Configuration for GAN loss.

    The discriminator model is configured separately in
    ``AutoencoderModelWrapperCfg.discriminator``.  This dataclass only
    holds loss-related settings (scheduling, weighting, regularisation).
    """
    # Loss type
    disc_loss: Literal["hinge", "ns", "ns_smooth"] = "ns_smooth"

    # Weights and scheduling
    disc_start: int = 0  # Step to start discriminator training
    disc_self_start: int | None = None  # Step to start self-supervised discriminator training
    disc_factor: float = 1.0  # Scale for generator loss from discriminator loss
    disc_weight: float = 0.3  # Weight for discriminator (lambda2)
    adaptive_weight: bool = False  # Use VQGAN-style adaptive weighting (nabla)

    # Regularization
    lecam_weight: float = 0.001  # LeCam regularization weight
    r1_gp_weight: float = 0.0  # R1 gradient penalty weight

    # Optimizer settings
    d_update_freq: int = 5 # Discriminator update frequency
    d_update_loss_threshold: float = -1.0e6  # Discriminator loss threshold for updates

    spectral_norm: bool = False  # Apply spectral normalization to discriminator


@register_loss("gan", GANCfg)
class GAN(AutoencodingLoss[GANCfg]):
    """GAN loss for autoencoder training.

    Pure loss function — the discriminator model is owned by the model
    wrapper and passed to the loss methods at call time.

    Supports:
    - Multiple loss types: hinge, non-saturating, non-saturating with label smoothing
    - LeCam regularization for stable training
    - R1 gradient penalty
    - VQGAN-style adaptive weighting
    - Delayed discriminator start
    """

    def __init__(self, cfg: GANCfg):
        super().__init__(cfg)

        assert cfg.disc_loss in ["hinge", "ns", "ns_smooth"], f"Unknown disc_loss type: {cfg.disc_loss}"

        self.r1_gp_weight = cfg.r1_gp_weight
        self.d_update_freq = cfg.d_update_freq
        self.d_update_loss_threshold = cfg.d_update_loss_threshold
        self.disc_factor = cfg.disc_factor
        self.disc_weight = cfg.disc_weight
        self.lecam_weight = cfg.lecam_weight

        self.disc_iter_start = cfg.disc_start
        if cfg.disc_self_start is not None and self.disc_iter_start >= 0:
            self.disc_self_start = cfg.disc_self_start
        else:
            self.disc_self_start = cfg.disc_start

        # Select loss functions
        if cfg.disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
            self.g_loss = hinge_g_loss
        elif cfg.disc_loss == "ns":
            self.disc_loss = ns_d_loss
            self.g_loss = ns_g_loss
        elif cfg.disc_loss == "ns_smooth":
            self.disc_loss = ns_d_loss_smooth
            self.g_loss = ns_g_loss
        else:
            raise ValueError(f"Unknown disc_loss type: {cfg.disc_loss}")

    def __call__(
        self, target, pred, *args, global_step: int = 0, for_discriminator: bool = False,
        rec_loss=None, last_layer=None,
        discriminator: nn.Module | None = None,
        lecam_ema_real: Tensor | None = None,
        lecam_ema_fake: Tensor | None = None,
        **kwargs,
    ) -> tuple[Float[Tensor, ""], dict]:
        """Compute GAN loss.

        Args:
            discriminator: The discriminator module (required when disc is active).
            lecam_ema_real/fake: LeCam EMA buffers (only needed for disc step).
        """
        # Before the specified step, don't apply the loss.
        # Return a 0-dim scalar (not new_zeros(1), which is shape [1]) so the
        # loss matches the `Float[Tensor, ""]` contract and callers can format
        # / accumulate it like every other scalar loss.
        if not self.is_active(global_step) or self.cfg.weight == 0:
            return target.new_zeros((), requires_grad=False), {}
        loss, info_dict = self.unweighted_loss(
            target, pred, *args, global_step=global_step, for_discriminator=for_discriminator,
            rec_loss=rec_loss, last_layer=last_layer,
            discriminator=discriminator,
            lecam_ema_real=lecam_ema_real, lecam_ema_fake=lecam_ema_fake,
            **kwargs,
        )
        return self.cfg.weight * loss, info_dict

    def get_discriminator_loss(
        self,
        discriminator: nn.Module,
        target: Tensor,
        pred: Tensor,
        global_step: int = 0,
        lecam_ema_real: Tensor | None = None,
        lecam_ema_fake: Tensor | None = None,
    ) -> tuple[Tensor, dict]:
        """Compute discriminator loss."""
        disc_factor = adopt_weight(self.disc_factor, global_step, self.disc_self_start)

        if disc_factor > 0.0:
            if discriminator.training and self.r1_gp_weight > 0.0:
                logits_real, r1_gp = r1_gradient_penalty(
                    discriminator, target, penalty_cost=self.cfg.r1_gp_weight)
            else:
                logits_real = discriminator(target)
                r1_gp = target.new_zeros(1)

            logits_fake = discriminator(pred.detach())

            # LeCam regularization
            if self.lecam_weight > 0.0 and lecam_ema_real is not None:
                lecam_loss = lecam_reg(
                    real_pred=logits_real.mean(),
                    fake_pred=logits_fake.mean(),
                    ema_real_pred=lecam_ema_real,
                    ema_fake_pred=lecam_ema_fake,
                )
                update_lecam_ema(lecam_ema_real, lecam_ema_fake, logits_real, logits_fake)
            else:
                lecam_loss = target.new_zeros(1)

            d_loss = self.disc_loss(logits_real, logits_fake)
            total_loss = (d_loss + self.lecam_weight * lecam_loss + r1_gp).squeeze()
        else:
            d_loss = target.new_zeros(())
            lecam_loss = target.new_zeros(())
            total_loss = target.new_zeros(())
            logits_real = target.new_zeros(())
            logits_fake = target.new_zeros(())
            r1_gp = target.new_zeros(())

        # Use .detach() instead of .item() to avoid CUDA sync stalls under DDP
        info_dict = {
            'd_total_loss': total_loss.detach(),
            'd_lecam_loss': lecam_loss.detach(),
            'd_loss': d_loss.detach(),
            'logits_real': logits_real.mean().detach(),
            'logits_fake': logits_fake.mean().detach(),
        }
        if self.cfg.r1_gp_weight > 0.0:
            info_dict['r1_gp'] = r1_gp.detach()

        return total_loss, info_dict

    def get_generator_loss(
        self,
        discriminator: nn.Module,
        target: Float[Tensor, "*batch"],
        pred: Float[Tensor, "*batch"],
        global_step: int = 0,
        rec_loss: Float[Tensor, ""] | None = None,
        last_layer: nn.Parameter | None = None,
    ) -> tuple[Float[Tensor, ""], dict]:
        """Compute generator loss (make discriminator think fake is real).

        When adaptive_weight is enabled, ``rec_loss`` and ``last_layer`` must
        be provided so that the VQGAN-style gradient-ratio weight (nabla) can
        be computed.  The final loss is ``disc_weight * nabla * disc_factor * g_loss``.
        """
        disc_factor = adopt_weight(self.disc_factor, global_step, self.disc_iter_start)

        if disc_factor > 0.0:
            logits_fake = discriminator(pred)
            g_loss = self.g_loss(logits_fake)

            if self.cfg.adaptive_weight and rec_loss is not None and last_layer is not None:
                adaptive_w = calculate_adaptive_weight(rec_loss, g_loss, last_layer)
            else:
                adaptive_w = 1.0

            d_weight = self.disc_weight * adaptive_w
        else:
            d_weight = 0.0
            adaptive_w = 0.0
            g_loss = target.new_zeros(())

        g_loss_weight = d_weight * disc_factor
        # Use .detach() instead of .item() to avoid CUDA sync stalls under DDP
        info_dict = {
            'g_loss': g_loss.detach(),
            'g_loss_weight': g_loss_weight if isinstance(g_loss_weight, float) else g_loss_weight.detach(),
            'adaptive_weight': adaptive_w if isinstance(adaptive_w, float) else adaptive_w.detach(),
        }

        return (g_loss_weight * g_loss).squeeze(), info_dict

    def unweighted_loss(
        self,
        target: Float[Tensor, "*batch"],
        pred: Float[Tensor, "*batch"],
        latent_dist: DiagonalGaussian | None = None,
        channel_dim: int = -1,
        global_step: int = 0,
        for_discriminator: bool = False,
        rec_loss: Float[Tensor, ""] | None = None,
        last_layer: nn.Parameter | None = None,
        discriminator: nn.Module | None = None,
        lecam_ema_real: Tensor | None = None,
        lecam_ema_fake: Tensor | None = None,
    ) -> tuple[Float[Tensor, ""], dict]:
        """Compute GAN loss (discriminator or generator side)."""
        if for_discriminator:
            loss, info_dict = self.get_discriminator_loss(
                discriminator=discriminator,
                target=target,
                pred=pred,
                global_step=global_step,
                lecam_ema_real=lecam_ema_real,
                lecam_ema_fake=lecam_ema_fake,
            )
        else:
            loss, info_dict = self.get_generator_loss(
                discriminator=discriminator,
                target=target,
                pred=pred,
                global_step=global_step,
                rec_loss=rec_loss,
                last_layer=last_layer,
            )
        return loss, info_dict
