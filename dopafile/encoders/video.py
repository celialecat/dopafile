"""Video encoder -- pass-through to Tribe V2.

Why pass-through?
-----------------
Tribe V2 already contains a production-grade video feature extractor
(built on DINOv2-video and InternVideo features).  Adding a second
video encoder would be redundant and waste GPU memory.  Instead, the
video modality is handled entirely within the :mod:`dopafile.tribe`
bridge -- this module exists only so that the encoder registry has
a consistent interface for all four modalities.

If in the future a custom video embedding (e.g. for thumbnail-only
analysis or short-form Reels) is needed, it can be implemented here
by subclassing :class:`BaseEncoder`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from dopafile.encoders.base import BaseEncoder

logger = logging.getLogger(__name__)


class VideoPassthroughEncoder(BaseEncoder):
    """Placeholder encoder: video features are extracted by Tribe V2 directly."""

    @property
    def embed_dim(self) -> int:
        return 0

    def encode(self, path: Path) -> np.ndarray:
        return np.array([], dtype=np.float32)

    def encode_batch(self, paths: list[Path]) -> np.ndarray:
        return np.empty((len(paths), 0), dtype=np.float32)
