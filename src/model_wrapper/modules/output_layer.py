import torch.nn as nn


class OutputLayer(nn.Module):
    """
    Final projection from hidden tokens to raw patch volumes.

    Args:
        hidden_size: Channel dimension of incoming token features.
        temporal_patch_size: Number of frames per temporal patch.
        patch_size: Spatial patch edge length (pixels).
        out_channels: Number of output channels (typically same as input C).
    """
    def __init__(self, hidden_size, temporal_patch_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear = nn.Linear(hidden_size, temporal_patch_size *
                                patch_size * patch_size * out_channels, bias=True)

    def forward(self, x):
        # x: [b, n, c]
        x = self.norm_final(x)
        x = self.linear(x)
        return x
