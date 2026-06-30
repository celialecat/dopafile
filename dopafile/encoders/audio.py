"""Audio encoder using CLAP.

Why CLAP?
---------
CLAP (Contrastive Language-Audio Pre-training) from LAION learns a
joint embedding space for audio and text through contrastive learning
on large-scale audio-text pairs.  The ``larger_clap_music_and_speech``
variant is trained on both music and speech data, making it suitable
for the full range of dopafile inputs (songs, podcasts, ad voiceovers,
sound effects).

Key properties:
  * Audio encoder: HTSAT (Hierarchical Token-Semantic Audio Transformer)
  * 512-dim embedding
  * Handles variable-length audio (internally chunked to 10 s windows)
  * Aligned with text, enabling cross-modal similarity

Alternatives considered:
  * **AudioMAE** -- strong self-supervised features but not aligned
    with language; harder to use for cross-modal explanation.
  * **HTSAT alone** -- serves as the audio backbone inside CLAP;
    using CLAP gives us the language alignment for free.
  * **Wav2Vec 2.0** -- speech-focused; weaker on music.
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

_DEFAULT_MODEL_ID = "laion/larger_clap_music_and_speech"


class CLAPEncoder(BaseEncoder):
    """Encode audio using the CLAP audio encoder."""

    def __init__(self, model_id: str = _DEFAULT_MODEL_ID, device: str = "auto") -> None:
        self.model_id = model_id
        self.device = device
        self._model: PreTrainedModel | None = None
        self._processor: ProcessorMixin | None = None
        self._device = "cpu"

    @property
    def embed_dim(self) -> int:
        return 512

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
        logger.info("CLAP loaded on %s", device)

    def _load_audio(self, path: Path) -> np.ndarray:
        import soundfile as sf

        waveform, sr = sf.read(str(path), dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        target_sr = 48_000
        if sr != target_sr:
            import julius
            import torch

            waveform_t = torch.from_numpy(waveform).unsqueeze(0)
            waveform_t = julius.resample_frac(waveform_t, sr, target_sr)
            waveform = waveform_t.squeeze(0).numpy()
        return np.asarray(waveform)

    def encode(self, path: Path) -> np.ndarray:
        return np.asarray(self.encode_batch([path])[0])

    def encode_batch(self, paths: list[Path]) -> np.ndarray:
        self._load()
        import torch

        waveforms = [self._load_audio(p) for p in paths]
        inputs = self._processor(
            audios=waveforms,
            sampling_rate=48_000,
            return_tensors="pt",
            padding=True,
        ).to(self._device)
        with torch.inference_mode():
            audio_features = self._model.get_audio_features(**inputs)
        embeddings = np.asarray(audio_features.cpu().numpy())
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        return embeddings / norms
