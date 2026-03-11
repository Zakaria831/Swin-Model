# swin_from_scratch/blocks.py
# -----------------------------------------------------------------------------
# This file defines the main Swin Transformer block.
#
# Purpose:
# A Swin block is the main repeated unit of the architecture. It combines:
# - Layer normalization
# - Window attention or shifted window attention
# - Residual connection
# - MLP
# - Another residual connection
#
# Main content:
# - SwinTransformerBlock: one block used repeatedly inside each stage
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import WindowAttention
from .drop_path import DropPath
from .utils import Mlp
from .window_ops import window_partition, window_reverse, compute_attention_mask


class SwinTransformerBlock(nn.Module):
    """
    A single Swin Transformer block:
        LN -> (W-MSA or SW-MSA) -> residual
        LN -> MLP -> residual

    Important implementation detail:
    the WindowAttention module is created with a fixed window_size, so during
    forward we always partition windows of that same size. If the feature map is
    smaller than the window, we pad it up to the window size and disable shifting.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: type[nn.Module] = nn.GELU,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        """
        Initialize a Swin Transformer block.

        Args:
            dim:
                Input feature dimension.
            num_heads:
                Number of attention heads.
            window_size:
                Size of the local attention window.
            shift_size:
                Shift size used for shifted window attention.
            mlp_ratio:
                Expansion ratio used inside the MLP hidden layer.
            qkv_bias:
                Whether to use bias in QKV projections.
            drop:
                Dropout probability applied to MLP and projection outputs.
            attn_drop:
                Dropout probability applied to attention weights.
            drop_path:
                Stochastic depth probability for the residual branch.
            act_layer:
                Activation layer used inside the MLP.
            norm_layer:
                Normalization layer used in the block.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if self.shift_size >= self.window_size:
            raise ValueError("shift_size must be smaller than window_size")

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim=dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        # Cache the attention mask for the most recent padded spatial size.
        self.register_buffer("_cached_attn_mask", None, persistent=False)
        self._cached_mask_meta: tuple[int, int, int, int] | None = None

    def _get_attn_mask(
        self,
        Hp: int,
        Wp: int,
        device: torch.device,
        window_size: int,
        shift_size: int,
    ) -> torch.Tensor | None:
        """
        Retrieve or build the attention mask used for shifted window attention.

        Args:
            Hp:
                Padded feature-map height.
            Wp:
                Padded feature-map width.
            device:
                Device on which the mask should live.
            window_size:
                Window size used for partitioning.
            shift_size:
                Shift size used for shifted attention.

        Returns:
            The cached or newly created attention mask, or None if shift_size == 0.
        """
        if shift_size == 0:
            return None

        meta = (Hp, Wp, window_size, shift_size)
        if (
            self._cached_attn_mask is None
            or self._cached_mask_meta != meta
            or self._cached_attn_mask.device != device
        ):
            self._cached_attn_mask = compute_attention_mask(
                H=Hp,
                W=Wp,
                window_size=window_size,
                shift_size=shift_size,
                device=device,
            )
            self._cached_mask_meta = meta

        return self._cached_attn_mask

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Forward pass of a Swin Transformer block.

        Args:
            x:
                Input tensor of shape (B, H*W, C).
            H:
                Height of the current feature map.
            W:
                Width of the current feature map.

        Returns:
            Output tensor of shape (B, H*W, C).
        """
        B, L, C = x.shape
        if L != H * W:
            raise ValueError(f"Input length {L} does not match H*W = {H*W}")

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Keep the attention window size fixed, as in the paper/official implementation.
        # If the feature map is too small, we disable shifting and pad up to window_size.
        window_size = self.window_size
        shift_size = 0 if min(H, W) <= window_size else self.shift_size

        pad_r = (window_size - W % window_size) % window_size
        pad_b = (window_size - H % window_size) % window_size

        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))

        Hp, Wp = x.shape[1], x.shape[2]

        if shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
            attn_mask = self._get_attn_mask(
                Hp=Hp,
                Wp=Wp,
                device=x.device,
                window_size=window_size,
                shift_size=shift_size,
            )
        else:
            shifted_x = x
            attn_mask = None

        x_windows = window_partition(shifted_x, window_size)
        x_windows = x_windows.view(-1, window_size * window_size, C)

        attn_windows = self.attn(x_windows, mask=attn_mask)

        attn_windows = attn_windows.view(-1, window_size, window_size, C)
        shifted_x = window_reverse(attn_windows, window_size, Hp, Wp)

        if shift_size > 0:
            x = torch.roll(shifted_x, shifts=(shift_size, shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x