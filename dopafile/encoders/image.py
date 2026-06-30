"""Image encoder using SigLIP.

Why SigLIP?
-----------
SigLIP (Sigmoid Loss for Language-Image Pre-training) replaces the
softmax-based contrastive loss in CLIP with a pairwise sigmoid loss.
This yields better zero-shot classification and retrieval accuracy on
standard benchmarks (ImageNet, COCO) while using fewer parameters and
being more memory-efficient during training.  The ``base-patch16-256``
variant strikes a good balance between quality and speed:
  * 86M vision parameters
  * 256 x 256 input resolution
  * 768-dim embedding

Alternatives considered:
  * **DINOv2** -- excellent self-supervised features but no native
    text alignment; would need a separate projection head.
  * **CLIP ViT-L/14** -- strong but larger (428M); SigLIP matches or
    exceeds its accuracy at lower cost.
  * **EVA-CLIP** -- competitive but requires specific training
    recipes; SigLIP is simpler to deploy.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dopafile.encoders.base import BaseEncoder

if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "google/siglip-base-patch16-256"


class SigLIPEncoder(BaseEncoder):
    """Encode images using the SigLIP vision encoder.

    The model is loaded lazily on the first call to :meth:`encode`.
    """

    def __init__(self, model_id: str = _DEFAULT_MODEL_ID, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = device
        self._model: PreTrainedModel | None = None
        self._processor: ProcessorMixin | None = None
        self._device = "cpu"

    @property
    def embed_dim(self) -> int:
        return 768

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(device).eval()
        self._device = device
        logger.info("SigLIP loaded on %s", device)

    def encode(self, path: Path) -> np.ndarray:
        return np.asarray(self.encode_batch([path])[0])

    def encode_batch(self, paths: list[Path]) -> np.ndarray:
        self._load()
        import torch
        from PIL import Image

        images = [Image.open(p).convert("RGB") for p in paths]
        inputs = self._processor(images=images, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            vision_out = self._model.get_image_features(**inputs)
        embeddings = np.asarray(vision_out.cpu().numpy())
        # L2-normalise.
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        return embeddings / norms
