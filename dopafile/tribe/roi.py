"""ROI (Region of Interest) analysis utilities.

Provides helpers to aggregate cortical predictions by HCP MMP1.0
parcellation regions and identify which brain areas respond most
strongly to a given stimulus.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def get_top_rois(
    activations: np.ndarray,
    k: int = 10,
    hemi: str = "both",
    mesh: str = "fsaverage5",
) -> list[str]:
    """Return the *k* ROIs with the highest mean activation.

    Falls back to an empty list if ``tribev2`` is not installed.
    """
    try:
        from tribev2.utils import get_topk_rois

        return list(get_topk_rois(activations, hemi=hemi, mesh=mesh, k=k))
    except ImportError:
        logger.warning("tribev2 not available; ROI analysis skipped.")
        return []


def summarise_by_roi(
    activations: np.ndarray,
    hemi: str = "both",
    mesh: str = "fsaverage5",
) -> dict[str, float]:
    """Mean activation per ROI.

    Returns an empty dict if ``tribev2`` is not installed.
    """
    try:
        from tribev2.utils import get_hcp_labels

        labels = get_hcp_labels(mesh=mesh, combine=False, hemi=hemi)
        roi_means: dict[str, float] = {}
        for name, vertices in labels.items():
            valid = vertices[vertices < activations.shape[0]]
            if len(valid) > 0:
                roi_means[name] = float(np.mean(activations[valid]))
        return roi_means
    except ImportError:
        logger.warning("tribev2 not available; ROI summary skipped.")
        return {}


class ROIAnalyser:
    """High-level interface for region-of-interest analysis."""

    def __init__(self, mesh: str = "fsaverage5", hemi: str = "both") -> None:
        self.mesh = mesh
        self.hemi = hemi

    def top_regions(self, activations: np.ndarray, k: int = 10) -> list[str]:
        return get_top_rois(activations, k=k, hemi=self.hemi, mesh=self.mesh)

    def region_scores(self, activations: np.ndarray) -> dict[str, float]:
        return summarise_by_roi(activations, hemi=self.hemi, mesh=self.mesh)
