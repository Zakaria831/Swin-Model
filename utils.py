# swin_from_scratch/utils.py
# -----------------------------------------------------------------------------
# This file contains small utility components used across the project.
#
# Main content:
# - to_2tuple: converts an integer into a tuple (x, x) when needed
# - Mlp: the feed-forward network used inside each Swin Transformer block
# -----------------------------------------------------------------------------

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def to_2tuple(x) -> Tuple[int, int]:
    """
    Convert a single integer into a 2-element tuple.

    Args:
        x:
            Either an integer or an already existing tuple.

    Returns:
        A tuple of the form (x, x) if x is an integer,
        or the original tuple if x is already a tuple.
    """
    if isinstance(x, tuple):
        return x
    return (x, x)


class Mlp(nn.Module):
    """
    Standard 2-layer MLP used inside Transformer blocks.

    This module applies:
        Linear -> Activation -> Dropout -> Linear -> Dropout
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: type[nn.Module] = nn.GELU,
        drop: float = 0.0,
    ) -> None:
        """
        Initialize the MLP module.

        Args:
            in_features:
                Input feature dimension.
            hidden_features:
                Hidden layer dimension. If None, it defaults to in_features.
            out_features:
                Output feature dimension. If None, it defaults to in_features.
            act_layer:
                Activation layer class to use between the two linear layers.
            drop:
                Dropout probability applied after each linear transformation.
        """
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the MLP.

        Args:
            x:
                Input tensor of shape (..., in_features).

        Returns:
            Output tensor of shape (..., out_features).
        """
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x