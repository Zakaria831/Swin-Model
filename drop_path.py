# swin_from_scratch/drop_path.py
# -----------------------------------------------------------------------------
# This file implements stochastic depth, also called DropPath.
#
# Purpose:
# During training, some residual branches are randomly dropped to regularize the model and improve generalization.
#
# Main content:
# - drop_path: function version
# - DropPath: nn.Module wrapper version
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn


def drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """
    Apply stochastic depth to the input tensor.

    Args:
        x:
            Input tensor of shape (B, ...), where B is the batch size.
        drop_prob:
            Probability of dropping the residual path.
        training:
            Whether the model is currently in training mode.

    Returns:
        The input tensor after stochastic depth is applied.
        If drop_prob is 0 or training is False, the input is returned unchanged.
    """
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """
    Module wrapper around the drop_path function.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        """
        Initialize the DropPath module.

        Args:
            drop_prob:
                Probability of dropping the residual path during training.
        """
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of DropPath.

        Args:
            x:
                Input tensor.

        Returns:
            Tensor after stochastic depth is applied.
        """
        return drop_path(x, self.drop_prob, self.training)