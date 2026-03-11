# swin_from_scratch/layers.py
# -----------------------------------------------------------------------------
# This file defines a full Swin stage.
#
# Purpose:
# A Swin stage is a sequence of Swin Transformer blocks, optionally followed by Patch Merging to reduce spatial resolution before the next stage.
#
# Main content:
# - BasicLayer: one hierarchical stage of the Swin Transformer
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import SwinTransformerBlock
from .patch_merging import PatchMerging


class BasicLayer(nn.Module):
    """
    One Swin stage:
    - several SwinTransformerBlocks
    - optional PatchMerging at the end
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: list[float] | float = 0.0,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        downsample: type[nn.Module] | None = PatchMerging,
    ) -> None:
        """
        Initialize one Swin stage.

        Args:
            dim:
                Input feature dimension for the stage.
            depth:
                Number of Swin blocks in this stage.
            num_heads:
                Number of attention heads used in each block.
            window_size:
                Local attention window size.
            mlp_ratio:
                Expansion ratio used inside the MLP of each block.
            qkv_bias:
                Whether to use bias in QKV projections.
            drop:
                Dropout probability used in blocks.
            attn_drop:
                Attention dropout probability used in blocks.
            drop_path:
                Stochastic depth probability, either a single float or one value per block.
            norm_layer:
                Normalization layer used in the stage.
            downsample:
                Downsampling module applied at the end of the stage,
                or None for the last stage.
        """
        super().__init__()
        self.dim = dim
        self.depth = depth

        if isinstance(drop_path, float):
            drop_path = [drop_path] * depth
        if len(drop_path) != depth:
            raise ValueError("drop_path must be a float or a list with length == depth")

        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(
        self,
        x: torch.Tensor,
        H: int,
        W: int,
    ) -> tuple[torch.Tensor, int, int, torch.Tensor, int, int]:
        """
        Forward pass of one Swin stage.

        Args:
            x:
                Input tensor of shape (B, H*W, C).
            H:
                Height of the current feature map.
            W:
                Width of the current feature map.

        Returns:
            A tuple containing:
            - stage_out:
                Output tensor before downsampling.
            - stage_H:
                Height before downsampling.
            - stage_W:
                Width before downsampling.
            - x:
                Output tensor after optional downsampling.
            - H:
                Height after optional downsampling.
            - W:
                Width after optional downsampling.
        """
        for blk in self.blocks:
            x = blk(x, H, W)

        stage_out = x
        stage_H, stage_W = H, W

        if self.downsample is not None:
            x, H, W = self.downsample(x, H, W)

        return stage_out, stage_H, stage_W, x, H, W