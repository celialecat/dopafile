"""Text encoder using ModernBERT.

Why ModernBERT?
---------------
ModernBERT (``answerdotai/ModernBERT-base``) modernises the BERT
architecture with rotary positional embeddings (RoPE), alternating
global / local attention, Flash Attention 2, and unpadding.  On the
MTEB benchmark suite it matches or exceeds similarly-sized models
(e.g. DeBERTa-v3-base) while being **2-4x faster** at inference.

Key properties:
  * 149M parameters
  * 8 192 token context window (vs. 512 for BERT)
  * 768-dim output embeddings
  * Native support for long-form content (articles, scripts)

Alternatives considered:
  * **Llama embeddings** -- powerful but >7B parameters; impractical
    as a feature encoder in a real-time pipeline.
  * **Qwen embeddings** -- good multilingual coverage but similarly
    large for latency-critical paths.
  * **all-MiniLM-L6-v2** -- fast but lower quality; ModernBERT is a
    better accuracy/speed trade-off for this use case.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dopafile.encoders.base import BaseEncoder

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "answerdotai/ModernBERT-base"


class ModernBERTEncoder(BaseEncoder):
    """Encode text using ModernBERT [CLS]-pooled embeddings."""

    def __init__(self, model_id: str = _DEFAULT_MODEL_ID, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = device
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._device = "cpu"

    @property
    def embed_dim(self) -> int:
        return 768

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(device).eval()
        self._device = device
        logger.info("ModernBERT loaded on %s", device)

    def encode(self, path: Path) -> np.ndarray:
        return np.asarray(self.encode_batch([path])[0])

    def encode_batch(self, paths: list[Path]) -> np.ndarray:
        self._load()
        import torch

        texts = [Path(p).read_text(encoding="utf-8") for p in paths]
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        ).to(self._device)
        with torch.inference_mode():
            outputs = self._model(**inputs)
        # CLS-pooling: first token.
        embeddings = np.asarray(outputs.last_hidden_state[:, 0, :].cpu().numpy())
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        return embeddings / norms
