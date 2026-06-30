"""Bridge between dopafile and Tribe V2.

Tribe V2 predicts fMRI brain responses on the **fsaverage5** cortical mesh
(~20 484 vertices) from video, audio, or text inputs.

This module handles:
  * Loading the pre-trained Tribe V2 model.
  * Converting arbitrary modalities (including images) into the event
    format expected by Tribe V2.
  * Running inference and returning the raw cortical activation map.

Tensor shapes
-------------
  * Input events DataFrame columns: type, filepath, start, duration, ...
  * Model output: ``(n_timesteps, n_vertices)``  where
    ``n_vertices ≈ 20 484`` (fsaverage5, both hemispheres).
  * Normalisation: predictions are z-scored per vertex within each run.

Batching
--------
  * Tribe V2 internally segments long stimuli into windows of
    ``duration_trs * TR`` seconds and processes them in DataLoader batches
    (default batch size 64).

Inference API
-------------
  ``TribeBridge.predict(path, content_type)`` → ``(preds, segments)``
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dopafile.core.types import ContentType

if TYPE_CHECKING:
    from tribev2 import TribeModel

logger = logging.getLogger(__name__)


def _image_to_video(image_path: Path, duration: float = 3.0, fps: int = 10) -> Path:
    """Convert a static image to a short video clip for Tribe V2 ingestion.

    Tribe V2 accepts video/audio/text but not raw images.  We synthesise a
    short video from the image so the visual encoder can extract features.

    Parameters
    ----------
    image_path:
        Path to the source image file.
    duration:
        Length of the synthesised clip in seconds.
    fps:
        Frame rate.

    Returns
    -------
    Path to the generated ``.mp4`` file.
    """
    from moviepy import ImageClip

    out_dir = Path(tempfile.mkdtemp(prefix="dopafile_img_"))
    video_path = out_dir / f"{image_path.stem}.mp4"
    clip = ImageClip(str(image_path), duration=duration)
    clip.write_videofile(
        str(video_path),
        codec="libx264",
        audio=False,
        fps=fps,
        logger=None,
    )
    return video_path


class TribeBridge:
    """Thin wrapper around :class:`tribev2.TribeModel` for dopafile.

    Parameters
    ----------
    tribe_repo:
        HuggingFace repo id (e.g. ``"facebook/tribev2"``) or local
        checkpoint directory.
    cache_folder:
        Feature-cache directory forwarded to Tribe V2.
    device:
        Torch device string.
    """

    def __init__(
        self,
        tribe_repo: str = "facebook/tribev2",
        cache_folder: str = "./dopafile_cache",
        device: str = "auto",
    ) -> None:
        self.tribe_repo = tribe_repo
        self.cache_folder = cache_folder
        self.device = device
        self._model: TribeModel | None = None  # lazy init

    def _load_model(self):
        """Lazily load the Tribe V2 model."""
        if self._model is not None:
            return
        from tribev2 import TribeModel

        logger.info("Loading Tribe V2 from %s …", self.tribe_repo)
        self._model = TribeModel.from_pretrained(
            self.tribe_repo,
            cache_folder=self.cache_folder,
            device=self.device,
        )
        logger.info("Tribe V2 loaded successfully.")

    def predict(
        self,
        path: Path | str,
        content_type: ContentType,
    ) -> tuple[np.ndarray, list]:
        """Run Tribe V2 inference on *path*.

        Parameters
        ----------
        path:
            Path to the input file.
        content_type:
            Modality of *path*.

        Returns
        -------
        preds : np.ndarray
            ``(n_timesteps, n_vertices)`` cortical predictions.
        segments : list
            Tribe V2 segment objects aligned with *preds*.
        """
        self._load_model()
        path = Path(path)

        if content_type == ContentType.IMAGE:
            video_path = _image_to_video(path)
            events = self._model.get_events_dataframe(video_path=str(video_path))
        elif content_type == ContentType.VIDEO:
            events = self._model.get_events_dataframe(video_path=str(path))
        elif content_type == ContentType.AUDIO:
            events = self._model.get_events_dataframe(audio_path=str(path))
        elif content_type == ContentType.TEXT:
            events = self._model.get_events_dataframe(text_path=str(path))
        else:
            raise ValueError(f"Unsupported content type: {content_type}")

        preds, segments = self._model.predict(events=events, verbose=False)
        # preds shape: (n_timesteps, n_vertices)

        # Z-score normalisation per vertex.
        mean = preds.mean(axis=0, keepdims=True)
        std = preds.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        preds_normed = np.asarray((preds - mean) / std)

        return preds_normed, segments
