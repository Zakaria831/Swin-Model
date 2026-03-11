# swin_from_scratch/model.py
# -----------------------------------------------------------------------------
# This file defines the full Swin Transformer model.
#
# Purpose:
# It assembles all building blocks of the architecture:
# - patch embedding
# - multiple hierarchical stages
# - final normalization and pooling
# - classification head
#
# It also provides backbone-style utilities to extract intermediate stage
# features for tasks other than classification.
# -----------------------------------------------------------------------------

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import BasicLayer
from .patch_embed import PatchEmbed
from .patch_merging import PatchMerging
from .utils import to_2tuple


class SwinTransformer(nn.Module):
    """
    Clean, modular Swin Transformer implementation.

    Default behavior:
        - forward(x): classification logits

    Additional backbone-style utilities:
        - forward_features(x): pooled final feature vector
        - forward_features(x, return_intermediate=True): list of stage features
        - forward_features(x, return_intermediate=True, as_dict=True): dict of stage features
    """

    def __init__(
        self,
        img_size: int | tuple[int, int] = 224,
        patch_size: int | tuple[int, int] = 4,
        in_chans: int = 3,
        num_classes: int = 1000,
        embed_dim: int = 96,
        depths: tuple[int, ...] = (2, 2, 6, 2),
        num_heads: tuple[int, ...] = (3, 6, 12, 24),
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        patch_norm: bool = True,
    ) -> None:
        """
        Initialize the full Swin Transformer model.

        Args:
            img_size:
                Input image size as an integer or tuple.
            patch_size:
                Patch size used in the initial patch embedding.
            in_chans:
                Number of input channels.
            num_classes:
                Number of output classes for classification.
            embed_dim:
                Embedding dimension of the first stage.
            depths:
                Number of blocks in each of the four stages.
            num_heads:
                Number of attention heads in each stage.
            window_size:
                Window size used for local attention.
            mlp_ratio:
                Expansion ratio inside the MLP blocks.
            qkv_bias:
                Whether to use bias in QKV projections.
            drop_rate:
                Dropout probability used in projections and MLPs.
            attn_drop_rate:
                Dropout probability used for attention weights.
            drop_path_rate:
                Maximum stochastic depth probability across the network.
            norm_layer:
                Normalization layer class.
            patch_norm:
                Whether to apply normalization after patch embedding.
        """
        super().__init__()

        if len(depths) != len(num_heads):
            raise ValueError("depths and num_heads must have the same length")

        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.num_layers = len(depths)
        self.num_features = embed_dim * (2 ** (self.num_layers - 1))

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if patch_norm else None,
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        total_depth = sum(depths)
        dpr = torch.linspace(0, drop_path_rate, total_depth).tolist()

        self.layers = nn.ModuleList()
        dim = embed_dim
        dp_offset = 0

        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=dim,
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[dp_offset: dp_offset + depths[i_layer]],
                norm_layer=norm_layer,
                downsample=None if (i_layer == self.num_layers - 1) else PatchMerging,
            )
            self.layers.append(layer)
            dp_offset += depths[i_layer]
            if i_layer < self.num_layers - 1:
                dim *= 2

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        """
        Initialize model weights.

        Args:
            m:
                Module whose weights are being initialized.

        Returns:
            None.
        """
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(
        self,
        x: torch.Tensor,
        return_intermediate: bool = False,
        as_dict: bool = False,
    ) -> torch.Tensor | list[torch.Tensor] | dict[str, torch.Tensor]:
        """
        Extract final or intermediate features from the model.

        Args:
            x:
                Input image tensor of shape (B, C, H, W).
            return_intermediate:
                If False, return the pooled final feature vector.
                If True, return the intermediate feature maps from all stages.
            as_dict:
                Used only when return_intermediate=True.
                If False, return a list of stage features.
                If True, return a dictionary of stage features.

        Returns:
            If return_intermediate=False:
                A tensor of shape (B, num_features).

            If return_intermediate=True and as_dict=False:
                A list of stage feature maps, each of shape (B, C_i, H_i, W_i).

            If return_intermediate=True and as_dict=True:
                A dictionary mapping stage names to feature maps.
        """
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)

        stage_features_list: list[torch.Tensor] = []
        stage_features_dict: dict[str, torch.Tensor] = {}
        last_stage_out: torch.Tensor | None = None

        for i, layer in enumerate(self.layers, start=1):
            stage_out, stage_H, stage_W, x, H, W = layer(x, H, W)
            last_stage_out = stage_out

            if return_intermediate:
                B, _, C = stage_out.shape
                feat = stage_out.view(B, stage_H, stage_W, C).permute(0, 3, 1, 2).contiguous()
                if as_dict:
                    stage_features_dict[f"stage{i}"] = feat
                else:
                    stage_features_list.append(feat)

        if return_intermediate:
            return stage_features_dict if as_dict else stage_features_list

        if last_stage_out is None:
            raise RuntimeError("No stage output was produced.")

        x = self.norm(last_stage_out)
        x = self.avgpool(x.transpose(1, 2)).squeeze(-1)
        return x

    def forward_backbone(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Convenience method for backbone-style usage.

        Args:
            x:
                Input image tensor of shape (B, C, H, W).

        Returns:
            A dictionary containing the feature maps of all stages.
        """
        return self.forward_features(x, return_intermediate=True, as_dict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the full model for classification.

        Args:
            x:
                Input image tensor of shape (B, C, H, W).

        Returns:
            Classification logits of shape (B, num_classes).
        """
        x = self.forward_features(x, return_intermediate=False)
        x = self.head(x)
        return x