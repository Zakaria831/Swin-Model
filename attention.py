# swin_from_scratch/attention.py
# -----------------------------------------------------------------------------
# This file implements the window-based multi-head self-attention module used in Swin Transformer.
#
# Purpose:
# Instead of computing attention over the entire image, Swin computes attention
# inside local windows. This module also includes relative position bias.
#
# Main content:
# - WindowAttention: attention inside a fixed-size local window
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn


class WindowAttention(nn.Module):
    """
    Window based multi-head self-attention (W-MSA / SW-MSA) with relative position bias.

    Input:
        x: (num_windows * B, N, C), where N = window_size * window_size
    """

    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Initialize the window attention module.

        Args:
            dim:
                Input feature dimension.
            window_size:
                Window size as (height, width).
            num_heads:
                Number of attention heads.
            qkv_bias:
                Whether to use bias in the QKV linear projections.
            attn_drop:
                Dropout probability applied to the attention weights.
            proj_drop:
                Dropout probability applied after the output projection.
        """
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads

        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                num_heads,
            )
        )

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        try:
            coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        except TypeError:
            coords = torch.stack(torch.meshgrid(coords_h, coords_w))
        coords_flatten = torch.flatten(coords, 1)

        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()

        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer(
            "relative_position_index",
            relative_position_index,
            persistent=False,
        )

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass of window attention.

        Args:
            x:
                Input tensor of shape (num_windows * B, N, C),
                where N is the number of tokens per window.
            mask:
                Optional attention mask of shape (num_windows, N, N),
                used for shifted window attention.

        Returns:
            Output tensor of shape (num_windows * B, N, C).
        """
        B_, N, C = x.shape

        expected_tokens = self.window_size[0] * self.window_size[1]
        if N != expected_tokens:
            raise ValueError(
                f"WindowAttention was initialized for {expected_tokens} tokens per window "
                f"but received N={N}. Make sure inputs are padded/partitioned with the "
                f"same window size used to build the module."
            )

        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ]
        relative_position_bias = relative_position_bias.view(
            N, N, self.num_heads
        ).permute(2, 0, 1).contiguous()

        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        x = x.transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x