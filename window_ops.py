# swin_from_scratch/window_ops.py
# -----------------------------------------------------------------------------
# This file contains utility operations related to windows in Swin Transformer.
#
# Purpose:
# Swin computes attention inside local windows instead of globally.
# This file provides:
# - window_partition: split a feature map into windows
# - window_reverse: rebuild the feature map from windows
# - compute_attention_mask: build the mask used for shifted window attention
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition a padded feature map into non-overlapping windows.

    Args:
        x:
            Input tensor of shape (B, H, W, C), where H and W must already
            be divisible by window_size.
        window_size:
            Size of each local attention window.

    Returns:
        A tensor of windows with shape
        (num_windows * B, window_size, window_size, C).
    """
    B, H, W, C = x.shape

    if H % window_size != 0 or W % window_size != 0:
        raise ValueError(
            f"window_partition expects H and W divisible by window_size, got "
            f"H={H}, W={W}, window_size={window_size}"
        )

    x = x.view(
        B,
        H // window_size,
        window_size,
        W // window_size,
        window_size,
        C,
    )
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(
        -1, window_size, window_size, C
    )
    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: int,
    H: int,
    W: int,
) -> torch.Tensor:
    """
    Reverse window partition.

    Args:
        windows:
            Window tensor of shape
            (num_windows * B, window_size, window_size, C).
        window_size:
            Size of each local window.
        H:
            Padded height of the target feature map. Must be divisible by window_size.
        W:
            Padded width of the target feature map. Must be divisible by window_size.

    Returns:
        Reconstructed feature map of shape (B, H, W, C).
    """
    if H % window_size != 0 or W % window_size != 0:
        raise ValueError(
            f"window_reverse expects H and W divisible by window_size, got "
            f"H={H}, W={W}, window_size={window_size}"
        )

    B = int(windows.shape[0] / ((H // window_size) * (W // window_size)))
    x = windows.view(
        B,
        H // window_size,
        W // window_size,
        window_size,
        window_size,
        -1,
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


def compute_attention_mask(
    H: int,
    W: int,
    window_size: int,
    shift_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    """
    Compute the attention mask for shifted window attention.

    Args:
        H:
            Padded feature-map height. Must be divisible by window_size.
        W:
            Padded feature-map width. Must be divisible by window_size.
        window_size:
            Size of each attention window.
        shift_size:
            Size of the cyclic shift used in shifted window attention.
        device:
            Torch device on which the mask should be created.

    Returns:
        The attention mask tensor of shape
        (num_windows, window_size*window_size, window_size*window_size),
        or None if shift_size == 0.
    """
    if shift_size == 0:
        return None

    if H % window_size != 0 or W % window_size != 0:
        raise ValueError(
            f"compute_attention_mask expects H and W divisible by window_size, got "
            f"H={H}, W={W}, window_size={window_size}"
        )

    img_mask = torch.zeros((1, H, W, 1), device=device)

    h_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    w_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )

    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1

    mask_windows = window_partition(img_mask, window_size)  # (nW, ws, ws, 1)
    mask_windows = mask_windows.view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float("-100.0"))
    attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))
    return attn_mask