"""Explainability module.

Generates human-readable explanations for predicted engagement scores
by analysing per-ROI activations and temporal engagement patterns.

Attribution techniques
----------------------
When the full differentiable pipeline is available, the following
gradient-based methods can be applied:

  * **Grad-CAM** -- gradient-weighted class activation maps over the
    last convolutional / attention layer of the vision encoder.
    Localises *which spatial region* drives engagement.

  * **Integrated Gradients** -- attribute the engagement score to each
    input feature by integrating gradients along a straight path from
    a baseline (black image / empty text) to the actual input.
    Model-agnostic and satisfies completeness axiom.

  * **SHAP (KernelSHAP)** -- approximate Shapley values for each
    input segment (sentence, image patch, audio window).  Computationally
    expensive but theoretically grounded.

  * **Attention visualisation** -- extract and average attention maps
    from the Tribe V2 Transformer encoder to show which time steps
    attend to which.

In the v1 pipeline, explanations are derived from the ROI activation
map (which regions responded most / least) and the temporal curve
(which moments scored highest / lowest).  This is a lighter-weight
proxy for full attribution that requires no gradient computation and
runs in O(n_vertices) time.
"""

from __future__ import annotations

import logging

import numpy as np

from dopafile.core.types import ContentType, ExplanationItem

logger = logging.getLogger(__name__)


# Templates for per-modality explanations.
_REGION_TEMPLATES: dict[str, str] = {
    "V1": (
        "Primary visual cortex (V1) {direction}.  This region processes "
        "low-level visual features like edges and contrast."
    ),
    "MT": (
        "Motion area (MT) {direction}.  Indicates {valence} motion "
        "energy in the stimulus."
    ),
    "FFC": (
        "Fusiform face complex (FFC) {direction}.  This suggests "
        "{valence} face-related processing."
    ),
    "STS": (
        "Superior temporal sulcus (STS) {direction}.  Associated with "
        "social cognition and audiovisual integration."
    ),
    "FEF": (
        "Frontal eye fields (FEF) {direction}.  Related to voluntary "
        "attention and saccade planning."
    ),
    "OFC": (
        "Orbitofrontal cortex (OFC) {direction}.  Linked to reward "
        "valuation and preference."
    ),
    "a24": (
        "Anterior cingulate (a24) {direction}.  Involved in conflict "
        "monitoring and motivational salience."
    ),
}


def _direction_text(value: float) -> tuple[str, str]:
    if value > 0.5:
        return "is strongly activated", "high"
    if value > 0:
        return "is moderately activated", "moderate"
    if value > -0.5:
        return "shows weak activation", "low"
    return "is suppressed", "very low"


class Explainer:
    """Generate per-region and temporal explanations."""

    def explain(
        self,
        content_type: ContentType,
        activations: np.ndarray,
        temporal_activations: np.ndarray | None,
        roi_scores: dict[str, float],
    ) -> list[ExplanationItem]:
        items: list[ExplanationItem] = []

        # --- ROI-level explanations ---
        for roi, value in sorted(roi_scores.items(), key=lambda x: -abs(x[1])):
            direction, valence = _direction_text(value)
            template = _REGION_TEMPLATES.get(roi)
            if template:
                description = template.format(direction=direction, valence=valence)
            else:
                description = f"Region {roi} {direction} (activation={value:.3f})."
            items.append(
                ExplanationItem(
                    region=roi,
                    description=description,
                    importance=abs(value),
                )
            )

        # --- Temporal explanations ---
        if temporal_activations is not None and len(temporal_activations) > 2:
            t_mean = temporal_activations.mean(axis=1) if temporal_activations.ndim == 2 else temporal_activations
            best_t = int(np.argmax(t_mean))
            worst_t = int(np.argmin(t_mean))
            items.append(
                ExplanationItem(
                    region="temporal_peak",
                    description=(
                        f"Peak predicted engagement at timestep {best_t}.  "
                        f"This moment contains the most neurally engaging "
                        f"content."
                    ),
                    importance=float(t_mean[best_t]),
                )
            )
            items.append(
                ExplanationItem(
                    region="temporal_trough",
                    description=(
                        f"Lowest predicted engagement at timestep {worst_t}.  "
                        f"Consider editing or replacing content in this "
                        f"segment."
                    ),
                    importance=float(abs(t_mean[worst_t])),
                )
            )

            # Early engagement (first 20 %).
            hook_end = max(1, len(t_mean) // 5)
            hook_mean = float(np.mean(t_mean[:hook_end]))
            if hook_mean < float(np.mean(t_mean)):
                items.append(
                    ExplanationItem(
                        region="early_engagement",
                        description=(
                            f"The first {hook_end} timesteps have below-average "
                            f"predicted engagement.  The opening may not "
                            f"capture attention quickly enough."
                        ),
                        importance=abs(hook_mean),
                    )
                )

        # Sort by importance descending.
        items.sort(key=lambda x: x.importance, reverse=True)
        return items
