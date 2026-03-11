# swin_from_scratch/factory.py
# -----------------------------------------------------------------------------
# This file provides convenient factory functions to build common Swin model variants.
#
# Purpose:
# Instead of manually specifying all architecture parameters every time, this file provides named constructors such as:
# - swin_tiny
# - swin_small
# - swin_base
# - build_swin(model_name)
# -----------------------------------------------------------------------------

from __future__ import annotations

from .model import SwinTransformer


def _build_with_overrides(defaults: dict, **kwargs) -> SwinTransformer:
    """
    Build a SwinTransformer using preset defaults, while allowing the user
    to override any parameter via kwargs.
    """
    config = {**defaults, **kwargs}
    return SwinTransformer(**config)


def swin_tiny(**kwargs) -> SwinTransformer:
    defaults = {
        "embed_dim": 96,
        "depths": (2, 2, 6, 2),
        "num_heads": (3, 6, 12, 24),
        "window_size": 7,
    }
    return _build_with_overrides(defaults, **kwargs)


def swin_small(**kwargs) -> SwinTransformer:
    defaults = {
        "embed_dim": 96,
        "depths": (2, 2, 18, 2),
        "num_heads": (3, 6, 12, 24),
        "window_size": 7,
    }
    return _build_with_overrides(defaults, **kwargs)


def swin_base(**kwargs) -> SwinTransformer:
    defaults = {
        "embed_dim": 128,
        "depths": (2, 2, 18, 2),
        "num_heads": (4, 8, 16, 32),
        "window_size": 7,
    }
    return _build_with_overrides(defaults, **kwargs)


def build_swin(model_name: str, **kwargs) -> SwinTransformer:
    name = model_name.lower()
    builders = {
        "swin_t": swin_tiny,
        "swin_tiny": swin_tiny,
        "swin_s": swin_small,
        "swin_small": swin_small,
        "swin_b": swin_base,
        "swin_base": swin_base,
    }
    if name not in builders:
        raise ValueError(
            f"Unknown model_name='{model_name}'. Available: {list(builders.keys())}"
        )
    return builders[name](**kwargs)