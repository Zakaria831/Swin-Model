# swin_from_scratch/patch_merging.py
# -----------------------------------------------------------------------------
# This file implements Patch Merging, the downsampling operation used between Swin stages.
#
# Purpose:
# It reduces the spatial resolution while increasing the channel dimension, similar to downsampling in CNNs.
#
# Main content:
# - PatchMerging: merges neighboring 2x2 patches into a lower-resolution representation with more channels.
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchMerging(nn.Module):
    """
    Merge neighboring 2x2 patches.
    Spatial size is halved, channel dimension is doubled.
    """

    def __init__(self, dim: int, norm_layer: type[nn.Module] = nn.LayerNorm) -> None:
        """
        Initialize the PatchMerging module.

        Args:
            dim:
                Input channel dimension.
            norm_layer:
                Normalization layer applied before channel reduction.
        """
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> tuple[torch.Tensor, int, int]:
        """
        Forward pass of PatchMerging.

        Args:
            x:
                Input tensor of shape (B, H*W, C).
            H:
                Height of the current feature map.
            W:
                Width of the current feature map.

        Returns:
            A tuple containing:
            - x:
                Output tensor of shape (B, H_out*W_out, 2*C).
            - H_out:
                Output height after merging.
            - W_out:
                Output width after merging.
        """
        B, L, C = x.shape
        if L != H * W:
            raise ValueError(f"Input length {L} does not match H*W = {H*W}")

        x = x.view(B, H, W, C)

        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        x = torch.cat([x0, x1, x2, x3], dim=-1)
        H_out, W_out = x.shape[1], x.shape[2]

        x = x.view(B, H_out * W_out, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)

        return x, H_out, W_out