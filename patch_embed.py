# swin_from_scratch/patch_embed.py
# -----------------------------------------------------------------------------
# This file implements the patch embedding step of Swin Transformer.
#
# Purpose:
# It converts an input image into a sequence of patch embeddings that can be processed by Transformer blocks.
#
# Main content:
# - PatchEmbed: splits the image into non-overlapping patches using Conv2d and projects each patch into an embedding space.
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import to_2tuple


class PatchEmbed(nn.Module):
    """
    Patch partition + linear embedding.

    Using a Conv2d with kernel_size=patch_size and stride=patch_size is
    equivalent to extracting non-overlapping patches and applying the same
    linear projection to each patch.
    """

    def __init__(
        self,
        img_size: int | tuple[int, int] = 224,
        patch_size: int | tuple[int, int] = 4,
        in_chans: int = 3,
        embed_dim: int = 96,
        norm_layer: type[nn.Module] | None = nn.LayerNorm,
    ) -> None:
        """
        Initialize the patch embedding module.

        Args:
            img_size:
                Input image size as an integer or tuple (H, W).
            patch_size:
                Patch size as an integer or tuple (patch_h, patch_w).
            in_chans:
                Number of input image channels.
            embed_dim:
                Dimension of the patch embeddings.
            norm_layer:
                Optional normalization layer applied after patch projection.
        """
        super().__init__()
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """
        Forward pass of patch embedding.

        Args:
            x:
                Input image tensor of shape (B, C, H, W).

        Returns:
            A tuple containing:
            - x:
                Patch embeddings of shape (B, L, embed_dim),
                where L = number of patches.
            - H_p:
                Height of the patch grid.
            - W_p:
                Width of the patch grid.
        """
        _, _, H, W = x.shape
        patch_h, patch_w = self.patch_size

        pad_h = (patch_h - H % patch_h) % patch_h
        pad_w = (patch_w - W % patch_w) % patch_w
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.proj(x)  # (B, embed_dim, H_p, W_p)
        H_p, W_p = x.shape[2], x.shape[3]

        x = x.flatten(2).transpose(1, 2)  # (B, H_p * W_p, embed_dim)

        if self.norm is not None:
            x = self.norm(x)

        return x, H_p, W_p
