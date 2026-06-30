"""Shared types and data structures for the dopafile pipeline."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class ContentType(enum.Enum):
    """Supported input modalities."""

    IMAGE = "image"
    TEXT = "text"
    AUDIO = "audio"
    VIDEO = "video"


# File extensions recognised for each modality.
EXTENSION_MAP: dict[str, ContentType] = {
    ".jpg": ContentType.IMAGE,
    ".jpeg": ContentType.IMAGE,
    ".png": ContentType.IMAGE,
    ".webp": ContentType.IMAGE,
    ".bmp": ContentType.IMAGE,
    ".tiff": ContentType.IMAGE,
    ".gif": ContentType.IMAGE,
    ".txt": ContentType.TEXT,
    ".md": ContentType.TEXT,
    ".wav": ContentType.AUDIO,
    ".mp3": ContentType.AUDIO,
    ".flac": ContentType.AUDIO,
    ".ogg": ContentType.AUDIO,
    ".aac": ContentType.AUDIO,
    ".mp4": ContentType.VIDEO,
    ".avi": ContentType.VIDEO,
    ".mkv": ContentType.VIDEO,
    ".mov": ContentType.VIDEO,
    ".webm": ContentType.VIDEO,
}


def detect_content_type(path: str | Path) -> ContentType:
    """Infer :class:`ContentType` from *path*'s file extension."""
    suffix = Path(path).suffix.lower()
    if suffix not in EXTENSION_MAP:
        raise ValueError(
            f"Unsupported file extension '{suffix}'. "
            f"Supported: {sorted(EXTENSION_MAP)}"
        )
    return EXTENSION_MAP[suffix]


@dataclass
class EngagementScore:
    """Predicted brain-engagement metric produced by the scorer.

    Attributes
    ----------
    score:
        Continuous engagement value in [0, 100].  Higher means the model
        predicts stronger neural engagement.
    confidence:
        Confidence of the prediction in [0, 1].
    uncertainty:
        Standard deviation of the score estimate.
    raw_activations:
        Full cortical activation vector (n_vertices,) on fsaverage5.
    roi_scores:
        Per-ROI mean activation for reward / attention regions.
    temporal_scores:
        Per-timestep engagement scores when available (videos/audio).
    """

    score: float
    confidence: float
    uncertainty: float
    raw_activations: np.ndarray | None = None
    roi_scores: dict[str, float] = field(default_factory=dict)
    temporal_scores: np.ndarray | None = None


@dataclass
class ExplanationItem:
    """A single explanation attached to a recommendation."""

    region: str
    description: str
    importance: float
    attribution_map: np.ndarray | None = None


@dataclass
class OptimizationProposal:
    """Proposed edit that should improve the engagement score.

    Attributes
    ----------
    category:
        Edit family (e.g. ``"contrast"``, ``"curiosity"``).
    description:
        Human-readable explanation of the suggested edit.
    predicted_delta:
        Expected change in engagement score.  When ``measured`` is
        ``True`` this is the *actual* score delta obtained by rendering
        the edit and re-scoring it through Tribe V2; otherwise it is a
        heuristic estimate.
    measured:
        Whether ``predicted_delta`` was verified by re-scoring a rendered
        candidate (closed-loop) rather than estimated heuristically.
    applied_params:
        Concrete parameters that realise the edit (e.g. enhancement
        multipliers) so it can be reproduced programmatically.
    details:
        Free-form supporting metadata.
    """

    category: str
    description: str
    predicted_delta: float
    measured: bool = False
    applied_params: dict[str, object] = field(default_factory=dict)
    details: dict[str, object] = field(default_factory=dict)


@dataclass
class DopaResult:
    """Full output of the dopafile pipeline.

    Attributes
    ----------
    content_type:
        Detected modality of the input.
    source_path:
        Path (or inline text) that was analysed.
    engagement:
        Predicted engagement score and metadata.
    explanations:
        Per-region / per-segment explanations.
    proposals:
        Optimisation suggestions.
    """

    content_type: ContentType
    source_path: str
    engagement: EngagementScore
    explanations: list[ExplanationItem] = field(default_factory=list)
    proposals: list[OptimizationProposal] = field(default_factory=list)
    improved_path: str | None = None
    optimized_score: float | None = None

    @property
    def improvement(self) -> float:
        """Measured score gain of the generated improved content, if any."""
        if self.optimized_score is None:
            return 0.0
        return self.optimized_score - self.engagement.score

    def __repr__(self) -> str:
        gain = ""
        if self.optimized_score is not None:
            gain = f", optimised={self.optimized_score:.1f} (+{self.improvement:.1f})"
        return (
            f"DopaResult(type={self.content_type.value}, "
            f"score={self.engagement.score:.1f}/100, "
            f"confidence={self.engagement.confidence:.2f}, "
            f"proposals={len(self.proposals)}{gain})"
        )
