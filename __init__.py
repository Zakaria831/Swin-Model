# swin_from_scratch/__init__.py
# -----------------------------------------------------------------------------
# This file makes the folder behave like a Python package and exposes the main
# public objects of the project so they can be imported more easily.
#
# Exposed objects:
# - SwinTransformer: the main model class
# - build_swin: generic factory function to build a model from its name
# - swin_tiny / swin_small / swin_base: preset model constructors
# -----------------------------------------------------------------------------

from .model import SwinTransformer
from .factory import build_swin, swin_tiny, swin_small, swin_base

__all__ = [
    "SwinTransformer",
    "build_swin",
    "swin_tiny",
    "swin_small",
    "swin_base",
]