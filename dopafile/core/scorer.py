"""Brain-response scoring: converts raw Tribe V2 cortical predictions into
an interpretable engagement metric.

The scorer focuses on ROIs associated with reward processing, attention, and
emotional salience (e.g. nucleus accumbens, ventral tegmental area,
orbitofrontal cortex, anterior cingulate, fusiform face area, superior
temporal sulcus).

The final score is a normalised 0-100 value derived from the weighted mean
activation across these ROIs, calibrated against a reference distribution
obtained from a diverse stimulus set.

Calibration
-----------
On first use with real predictions the scorer collects a running mean / std
of the raw engagement signal and uses z-score normalisation mapped through
a sigmoid to [0, 100].  When no calibration data is available, a sensible
default (mean=0, std=1) is used and the ``confidence`` field is lowered.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dopafile.core.types import EngagementScore

logger = logging.getLogger(__name__)

# HCP MMP1.0 ROI names associated with reward, attention, and salience.
# These live on the fsaverage5 mesh (10 242 vertices per hemisphere,
# 20 484 total).  The actual vertex indices are resolved lazily at
# runtime via tribev2 utilities when available, and otherwise through a
# fallback whole-brain average.
REWARD_ROIS = [
    "OFC",       # orbitofrontal cortex
    "10r",       # area 10r (frontal pole / reward)
    "10v",       # area 10v
    "11l",       # area 11l (medial OFC)
    "13l",       # area 13l
    "a24",       # anterior cingulate (area 24)
    "p32",       # perigenual anterior cingulate
    "25",        # subgenual cingulate
]

ATTENTION_ROIS = [
    "FEF",       # frontal eye field
    "IPS1",      # intraparietal sulcus 1
    "7Am",       # superior parietal (attention)
    "7Pm",       # superior parietal (attention)
    "V1",        # primary visual (saliency baseline)
    "MT",        # motion area
    "FFC",       # fusiform face complex
    "STS",       # superior temporal sulcus
]

DEFAULT_WEIGHTS: dict[str, float] = {
    # Reward ROIs get higher weight.
    **{roi: 2.0 for roi in REWARD_ROIS},
    # Attention ROIs get moderate weight.
    **{roi: 1.0 for roi in ATTENTION_ROIS},
}


@dataclass
class CalibrationState:
    """Running statistics for z-score calibration."""

    n: int = 0
    mean: float = 0.0
    var: float = 1.0

    def update(self, value: float) -> None:
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        delta2 = value - self.mean
        self.var += (delta * delta2 - self.var) / self.n

    @property
    def std(self) -> float:
        return max(float(np.sqrt(self.var)), 1e-8)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"n": self.n, "mean": self.mean, "var": self.var})
        )

    @classmethod
    def load(cls, path: Path) -> "CalibrationState":
        data = json.loads(path.read_text())
        return cls(**data)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class BrainResponseScorer:
    """Convert cortical activation maps to an engagement score.

    Parameters
    ----------
    roi_weights:
        Mapping of ROI name to importance weight.
    calibration_path:
        Path to a JSON file storing running calibration statistics.
        Created automatically on first use.
    """

    roi_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    calibration_path: Path | None = None
    _calibration: CalibrationState = field(
        default_factory=CalibrationState, repr=False
    )

    def __post_init__(self) -> None:
        if self.calibration_path and Path(self.calibration_path).exists():
            self._calibration = CalibrationState.load(Path(self.calibration_path))

    def _resolve_roi_indices(self) -> dict[str, np.ndarray]:
        """Attempt to resolve ROI vertex indices using tribev2 utilities."""
        try:
            from tribev2.utils import get_hcp_roi_indices

            roi_indices: dict[str, np.ndarray] = {}
            for roi in self.roi_weights:
                try:
                    indices = get_hcp_roi_indices(roi, hemi="both", mesh="fsaverage5")
                    roi_indices[roi] = indices
                except (ValueError, KeyError):
                    pass
            return roi_indices
        except ImportError:
            return {}

    def score(
        self,
        activations: np.ndarray,
        temporal_activations: np.ndarray | None = None,
        update_calibration: bool = True,
    ) -> EngagementScore:
        """Compute engagement from a cortical activation map.

        Parameters
        ----------
        activations:
            Array of shape ``(n_vertices,)`` with mean brain activation
            across time-steps (or a single snapshot).
        temporal_activations:
            Optional ``(n_timesteps, n_vertices)`` array for computing a
            per-timestep engagement curve.
        update_calibration:
            When ``True`` (default) the raw value updates the running
            calibration statistics.  Set to ``False`` for transient
            evaluations (e.g. scoring many candidate edits during a
            closed-loop optimisation search) so the calibration
            distribution is not biased by synthetic variants.

        Returns
        -------
        EngagementScore
        """
        roi_indices = self._resolve_roi_indices()
        roi_scores: dict[str, float] = {}
        weighted_sum = 0.0
        total_weight = 0.0

        if roi_indices:
            for roi, weight in self.roi_weights.items():
                if roi in roi_indices:
                    mean_act = float(np.mean(activations[roi_indices[roi]]))
                    roi_scores[roi] = mean_act
                    weighted_sum += weight * mean_act
                    total_weight += weight
        else:
            # Fallback: use global mean activation.
            weighted_sum = float(np.mean(activations))
            total_weight = 1.0

        raw_value = weighted_sum / max(total_weight, 1e-8)

        # Calibrate.
        if update_calibration:
            self._calibration.update(raw_value)
        z = (raw_value - self._calibration.mean) / self._calibration.std
        score = float(_sigmoid(z) * 100.0)

        # Confidence heuristic: increases with calibration sample count.
        confidence = float(min(1.0, self._calibration.n / 50.0))

        # Uncertainty from the calibration standard deviation.
        uncertainty = float(self._calibration.std)

        # Temporal scores.
        temporal_scores = None
        if temporal_activations is not None:
            per_t = []
            for t in range(temporal_activations.shape[0]):
                act_t = temporal_activations[t]
                if roi_indices:
                    ws = 0.0
                    tw = 0.0
                    for roi, weight in self.roi_weights.items():
                        if roi in roi_indices:
                            ws += weight * float(np.mean(act_t[roi_indices[roi]]))
                            tw += weight
                    per_t.append(ws / max(tw, 1e-8))
                else:
                    per_t.append(float(np.mean(act_t)))
            temporal_scores = np.array(per_t)

        if update_calibration and self.calibration_path:
            self._calibration.save(Path(self.calibration_path))

        return EngagementScore(
            score=score,
            confidence=confidence,
            uncertainty=uncertainty,
            raw_activations=activations,
            roi_scores=roi_scores,
            temporal_scores=temporal_scores,
        )
