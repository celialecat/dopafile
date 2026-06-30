"""Base encoder interface and registry.

Architecture choice rationale
-----------------------------
We define a minimal ``BaseEncoder`` ABC so that new modalities can be added
by subclassing and registering a single class.  Each encoder produces a
numpy embedding vector of shape ``(embed_dim,)``.  The embed_dim is
encoder-specific but is projected to a common dimension by the fusion
layer before being fed to Tribe V2.

Chosen encoders (justification in each module's docstring):

* **Image** -- SigLIP (``google/siglip-base-patch16-256``):
  state-of-the-art vision-language alignment with strong zero-shot
  transfer; outperforms CLIP on retrieval benchmarks while being
  more parameter-efficient.

* **Text** -- ModernBERT (``answerdotai/ModernBERT-base``):
  recent encoder-only Transformer with rotary positional embeddings,
  unpadding, and Flash Attention; strong on NLU benchmarks while being
  significantly faster than comparable models.

* **Audio** -- CLAP (``laion/larger_clap_music_and_speech``):
  contrastive language-audio pre-training model covering both music
  and speech; produces embeddings aligned with text, enabling
  cross-modal reasoning about sound content.

* **Video** -- the video modality is handled natively by Tribe V2's
  own video feature extractor (InternVideo / DINOv2 video), so no
  separate encoder is needed at the dopafile level.
"""

from __future__ import annotations

import abc
from pathlib import Path

import numpy as np

from dopafile.core.types import ContentType


class BaseEncoder(abc.ABC):
    """Abstract base for modality encoders."""

    @property
    @abc.abstractmethod
    def embed_dim(self) -> int:
        """Dimensionality of the output embedding."""

    @abc.abstractmethod
    def encode(self, path: Path) -> np.ndarray:
        """Encode the file at *path* into a 1-D embedding vector.

        Returns
        -------
        np.ndarray of shape ``(embed_dim,)``
        """

    @abc.abstractmethod
    def encode_batch(self, paths: list[Path]) -> np.ndarray:
        """Encode multiple files.

        Returns
        -------
        np.ndarray of shape ``(batch, embed_dim)``
        """


def get_encoder(content_type: ContentType) -> BaseEncoder:
    """Return the default encoder for *content_type*.

    Encoders are instantiated lazily (model weights loaded on first
    ``.encode()`` call).
    """
    if content_type == ContentType.IMAGE:
        from dopafile.encoders.image import SigLIPEncoder

        return SigLIPEncoder()
    if content_type == ContentType.TEXT:
        from dopafile.encoders.text import ModernBERTEncoder

        return ModernBERTEncoder()
    if content_type == ContentType.AUDIO:
        from dopafile.encoders.audio import CLAPEncoder

        return CLAPEncoder()
    if content_type == ContentType.VIDEO:
        from dopafile.encoders.video import VideoPassthroughEncoder

        return VideoPassthroughEncoder()
    raise ValueError(f"No encoder registered for {content_type}")
