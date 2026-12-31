"""Lossless matrix packing. Metal inference is available in texel.model."""

from .codec import PackedMatrix, pack

__all__ = ["PackedMatrix", "pack"]
