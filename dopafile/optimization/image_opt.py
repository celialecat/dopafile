"""Image optimisation module.

Two complementary layers:

1. **Heuristic proposals** (:meth:`ImageOptimizer.propose`) -- fast,
   interpretable suggestions derived from the predicted brain response
   (ROI activations + overall score).  Always available, no re-scoring.

2. **Closed-loop optimisation** (:meth:`ImageOptimizer.optimize`) -- when
   a ``score_fn`` is supplied, the optimiser actually *renders* candidate
   edits (photometric / crop adjustments) and re-scores each one through
   Tribe V2, searching the edit space for the parameter set that
   maximises the measured engagement score.  A semantic-preservation
   guard (SigLIP cosine similarity to the original) rejects edits that
   drift too far from the original content, so the returned image keeps
   the same subject while scoring higher.  The verified best edit is
   written to disk and its proposals carry ``measured=True`` deltas.

Modification categories
-----------------------
  * **Contrast / brightness / saturation / sharpness** -- low-level
    adjustments that shift the histogram towards higher-saliency
    distributions.
  * **Composition / framing** -- centred (rule-of-thirds) cropping.
  * **Facial emphasis** -- when fusiform-face-complex activation is low.
  * **Background simplification / visual saliency** -- de-cluttering
    suggestions for very low scores.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import numpy as np

from dopafile.core.types import (
    EngagementScore,
    ExplanationItem,
    OptimizationProposal,
)
from dopafile.optimization.base import (
    BaseOptimizer,
    OptimizationResult,
    ScoreFn,
)
from dopafile.optimization.search import hill_climb
from dopafile.optimization.transforms import (
    IDENTITY_PARAMS,
    PARAM_BOUNDS,
    describe_params,
    render_to_file,
)

logger = logging.getLogger(__name__)

# Minimum SigLIP cosine similarity between edited and original image for
# the edit to count as semantics-preserving.
_DEFAULT_SEMANTIC_THRESHOLD = 0.88


class _SemanticGuard(Protocol):
    """Minimal interface for an image encoder used as a semantic guard."""

    def encode(self, path: Path) -> np.ndarray: ...


class ImageOptimizer(BaseOptimizer):
    """Propose and (optionally) generate improved images.

    Parameters
    ----------
    semantic_guard:
        Optional image encoder (e.g. ``SigLIPEncoder``) used to reject
        edits that change the image content too much.  When ``None`` the
        photometric edit space is trusted to be content-preserving.
    semantic_threshold:
        Minimum cosine similarity for an edit to be accepted.
    max_evaluations:
        Cap on Tribe V2 re-scoring calls during the search.
    """

    def __init__(
        self,
        semantic_guard: _SemanticGuard | None = None,
        semantic_threshold: float = _DEFAULT_SEMANTIC_THRESHOLD,
        max_evaluations: int = 24,
    ) -> None:
        self.semantic_guard: _SemanticGuard | None = semantic_guard
        self.semantic_threshold = semantic_threshold
        self.max_evaluations = max_evaluations

    # ------------------------------------------------------------------
    # Heuristic proposals
    # ------------------------------------------------------------------
    def propose(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
    ) -> list[OptimizationProposal]:
        proposals: list[OptimizationProposal] = []
        score = engagement.score

        if score < 60:
            proposals.append(
                OptimizationProposal(
                    category="contrast",
                    description=(
                        "Increase contrast by 15-25 %. Low predicted activation "
                        "in early visual areas suggests the image may lack "
                        "tonal range."
                    ),
                    predicted_delta=5.0,
                    details={"adjustment": "+20 %"},
                )
            )

        if score < 70:
            proposals.append(
                OptimizationProposal(
                    category="saturation",
                    description=(
                        "Boost colour saturation moderately (+10-20 %). "
                        "Warmer, more vivid colours tend to increase predicted "
                        "engagement in reward-associated cortical regions."
                    ),
                    predicted_delta=3.0,
                    details={"adjustment": "+15 %"},
                )
            )

        ffc_score = engagement.roi_scores.get("FFC", 0.0)
        if ffc_score < 0.0:
            proposals.append(
                OptimizationProposal(
                    category="facial_emphasis",
                    description=(
                        "Low activation in the fusiform face complex. If the "
                        "image contains faces, consider tighter framing or "
                        "better lighting on the face."
                    ),
                    predicted_delta=4.0,
                    details={"roi": "FFC", "current_activation": ffc_score},
                )
            )

        proposals.append(
            OptimizationProposal(
                category="composition",
                description=(
                    "Apply rule-of-thirds cropping to place the main subject "
                    "at an intersection point.  This aligns with saccade "
                    "patterns predicted by the attention-area activations."
                ),
                predicted_delta=2.0,
            )
        )

        if score < 50:
            proposals.append(
                OptimizationProposal(
                    category="background",
                    description=(
                        "Simplify the background.  High visual clutter "
                        "dilutes predicted attention in parietal areas."
                    ),
                    predicted_delta=4.0,
                )
            )

        proposals.append(
            OptimizationProposal(
                category="brightness",
                description=(
                    "Ensure the image is not under-exposed.  A slight "
                    "brightness increase (+5-10 %) can improve predicted "
                    "engagement in low-light images."
                ),
                predicted_delta=1.5,
            )
        )

        proposals.sort(key=lambda p: p.predicted_delta, reverse=True)
        return proposals

    # ------------------------------------------------------------------
    # Closed-loop optimisation
    # ------------------------------------------------------------------
    def optimize(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
        score_fn: ScoreFn | None = None,
        work_dir: Path | None = None,
    ) -> OptimizationResult:
        if score_fn is None:
            return super().optimize(path, engagement, explanations)

        path = Path(path)
        work_dir = Path(work_dir) if work_dir else path.parent / ".dopafile_opt"
        work_dir.mkdir(parents=True, exist_ok=True)
        cand_path = work_dir / f"_cand{path.suffix or '.png'}"

        guard_ref = self._encode_guard(path)

        def objective(params: dict[str, float]) -> float:
            render_to_file(path, params, cand_path)
            if guard_ref is not None and not self._semantics_preserved(
                guard_ref, cand_path
            ):
                # Penalise edits that change the content too much.
                return -1e9
            return score_fn(cand_path)

        result = hill_climb(
            objective,
            init=dict(IDENTITY_PARAMS),
            bounds=PARAM_BOUNDS,
            max_evaluations=self.max_evaluations,
        )

        proposals: list[OptimizationProposal] = []
        improved_path: str | None = None
        optimized_score: float | None = None

        changes = describe_params(result.best_params)
        if result.gain > 0.1 and changes:
            improved = work_dir / f"{path.stem}_optimized{path.suffix or '.png'}"
            render_to_file(path, result.best_params, improved)
            improved_path = str(improved)
            optimized_score = result.best_score
            proposals.append(
                OptimizationProposal(
                    category="photometric",
                    description=(
                        "Verified edit (re-scored through Tribe V2): "
                        + ", ".join(changes)
                        + f". Raises predicted engagement by "
                        f"{result.gain:.1f} points."
                    ),
                    predicted_delta=float(result.gain),
                    measured=True,
                    applied_params={
                        k: round(float(v), 3) for k, v in result.best_params.items()
                    },
                    details={
                        "evaluations": result.n_evaluations,
                        "baseline_score": round(result.init_score, 2),
                        "optimized_score": round(result.best_score, 2),
                    },
                )
            )

        # Always include the heuristic proposals as additional ideas.
        proposals.extend(self.propose(path, engagement, explanations))
        proposals.sort(key=lambda p: (p.measured, p.predicted_delta), reverse=True)

        return OptimizationResult(
            proposals=proposals,
            improved_path=improved_path,
            baseline_score=result.init_score,
            optimized_score=optimized_score,
        )

    # ------------------------------------------------------------------
    # Semantic-preservation guard
    # ------------------------------------------------------------------
    def _encode_guard(self, path: Path):
        if self.semantic_guard is None:
            return None
        try:
            return self.semantic_guard.encode(path)
        except Exception as exc:  # pragma: no cover - guard is best-effort
            logger.warning("Semantic guard unavailable (%s); skipping.", exc)
            self.semantic_guard = None
            return None

    def _semantics_preserved(self, reference, cand_path: Path) -> bool:
        if self.semantic_guard is None:
            return True
        cand = self.semantic_guard.encode(cand_path)
        sim = float(
            np.dot(reference, cand)
            / (np.linalg.norm(reference) * np.linalg.norm(cand) + 1e-8)
        )
        return sim >= self.semantic_threshold
