from src.registry import Registry

from .autoencoder import Autoencoder, AutoencoderCfg, EncoderOutput


_autoencoder_registry = Registry(Autoencoder, AutoencoderCfg)


def get_autoencoder(cfg: AutoencoderCfg, d_in: int) -> Autoencoder:
    autoencoder = _autoencoder_registry.build(cfg, d_in)

    # Load latent statistics if path is provided
    if cfg.stats_path is not None:
        autoencoder.load_latent_statistics(cfg.stats_path)

    return autoencoder


register_autoencoder = _autoencoder_registry.register

from .autoencoder_vjepa2_kmeans_multi_query_pe_shared_identity import (
    AutoencoderVJepa2KmeansMultiQueryPESharedIdentity,
    AutoencoderVJepa2KmeansMultiQueryPESharedIdentityCfg,
)

__all__ = [
    "Autoencoder", "AutoencoderCfg", "EncoderOutput",
    "AutoencoderVJepa2KmeansMultiQueryPESharedIdentity",
    "AutoencoderVJepa2KmeansMultiQueryPESharedIdentityCfg",
    "get_autoencoder", "register_autoencoder",
]
