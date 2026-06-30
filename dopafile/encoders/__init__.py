"""Modality-specific encoders.

Each encoder maps raw content into a fixed-dimension latent vector that
can be projected into the shared multimodal representation consumed by
the Tribe V2 bridge.

The encoder hierarchy follows a plug-in pattern: subclass
:class:`BaseEncoder` and register via :func:`get_encoder`.
"""

from dopafile.encoders.base import BaseEncoder, get_encoder

__all__ = ["BaseEncoder", "get_encoder"]
