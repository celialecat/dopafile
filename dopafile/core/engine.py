"""Central orchestrator that wires together encoders, Tribe V2, scoring,
optimisation, and explainability into a single ``DopaEngine.analyse()``
call.
"""

from __future__ import annotations

import logging
from pathlib import Path

from dopafile.core.scorer import BrainResponseScorer
from dopafile.core.types import (
    ContentType,
    DopaResult,
    EngagementScore,
    detect_content_type,
)
from dopafile.explain.explainer import Explainer
from dopafile.optimization.base import get_optimizer
from dopafile.tribe.bridge import TribeBridge

logger = logging.getLogger(__name__)


class DopaEngine:
    """End-to-end brain-engagement prediction and content optimisation.

    Parameters
    ----------
    tribe_repo:
        HuggingFace repo id or local path for the Tribe V2 checkpoint.
    cache_folder:
        Directory used by Tribe V2 for feature caching.
    device:
        Torch device string (``"auto"`` selects CUDA when available).
    optimize:
        Whether to run the optimisation module after scoring.
    explain:
        Whether to generate per-region explanations.
    calibration_path:
        Optional path for persisting calibration statistics.
    """

    def __init__(
        self,
        tribe_repo: str = "facebook/tribev2",
        cache_folder: str = "./dopafile_cache",
        device: str = "auto",
        optimize: bool = True,
        explain: bool = True,
        closed_loop: bool = True,
        calibration_path: str | None = None,
    ) -> None:
        self.tribe_repo = tribe_repo
        self.cache_folder = cache_folder
        self.device = device
        self._optimize = optimize
        self._explain = explain
        self._closed_loop = closed_loop

        self._bridge = TribeBridge(
            tribe_repo=tribe_repo,
            cache_folder=cache_folder,
            device=device,
        )

        cal = Path(calibration_path) if calibration_path else None
        self._scorer = BrainResponseScorer(calibration_path=cal)
        self._explainer = Explainer()

    def analyse(
        self,
        path: str | Path,
        content_type: ContentType | None = None,
        text: str | None = None,
    ) -> DopaResult:
        """Run the full pipeline on a single piece of content.

        Parameters
        ----------
        path:
            File path to the content.  For inline text you may also pass
            *text* directly and set ``content_type=ContentType.TEXT``.
        content_type:
            If ``None``, inferred from the file extension.
        text:
            Inline text content (alternative to passing a ``.txt`` file).

        Returns
        -------
        DopaResult
        """
        if text is not None:
            content_type = ContentType.TEXT
            # Write text to a temporary file so Tribe V2 can process it.
            import tempfile

            tmp = Path(tempfile.mkdtemp(dir=self.cache_folder)) / "input.txt"
            tmp.write_text(text, encoding="utf-8")
            path = tmp
        else:
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(f"Content file not found: {path}")

        if content_type is None:
            content_type = detect_content_type(path)

        logger.info("Analysing %s [%s]", path, content_type.value)

        # --- 1. Brain prediction via Tribe V2 ---
        preds, segments = self._bridge.predict(path, content_type)
        # preds: (n_timesteps, n_vertices)

        mean_activation = preds.mean(axis=0)  # (n_vertices,)
        temporal_activations = preds if preds.shape[0] > 1 else None

        # --- 2. Scoring ---
        engagement = self._scorer.score(
            mean_activation,
            temporal_activations=temporal_activations,
        )

        # --- 3. Explainability ---
        explanations = []
        if self._explain:
            explanations = self._explainer.explain(
                content_type=content_type,
                activations=mean_activation,
                temporal_activations=temporal_activations,
                roi_scores=engagement.roi_scores,
            )

        # --- 4. Optimisation proposals ---
        proposals = []
        improved_path: str | None = None
        optimized_score: float | None = None
        if self._optimize:
            optimizer = get_optimizer(content_type)
            score_fn = self._make_score_fn(content_type) if self._closed_loop else None
            opt = optimizer.optimize(
                path=Path(path),
                engagement=engagement,
                explanations=explanations,
                score_fn=score_fn,
                work_dir=Path(self.cache_folder) / "optimized",
            )
            proposals = opt.proposals
            improved_path = opt.improved_path
            optimized_score = opt.optimized_score

        return DopaResult(
            content_type=content_type,
            source_path=str(path),
            engagement=engagement,
            explanations=explanations,
            proposals=proposals,
            improved_path=improved_path,
            optimized_score=optimized_score,
        )

    def _make_score_fn(self, content_type: ContentType):
        """Build a black-box engagement scorer for optimisation search.

        The returned callable runs the full Tribe V2 → scorer pipeline on
        a candidate file and returns its 0-100 engagement score *without*
        mutating the running calibration statistics (so scoring many
        candidate edits does not bias the distribution).
        """

        def score_fn(candidate: Path) -> float:
            preds, _ = self._bridge.predict(Path(candidate), content_type)
            mean_act = preds.mean(axis=0)
            temporal = preds if preds.shape[0] > 1 else None
            engagement = self._scorer.score(
                mean_act,
                temporal_activations=temporal,
                update_calibration=False,
            )
            return engagement.score

        return score_fn

    def score_only(
        self,
        path: str | Path,
        content_type: ContentType | None = None,
    ) -> EngagementScore:
        """Lightweight variant that returns only the engagement score.

        Skips explanation and optimisation (no candidate re-scoring) for
        speed.
        """
        prev_opt, prev_explain = self._optimize, self._explain
        self._optimize = self._explain = False
        try:
            result = self.analyse(path, content_type=content_type)
        finally:
            self._optimize, self._explain = prev_opt, prev_explain
        return result.engagement

    def compare(
        self,
        paths: list[str | Path],
    ) -> list[DopaResult]:
        """Analyse multiple items and return results sorted by score (desc)."""
        results = [self.analyse(p) for p in paths]
        results.sort(key=lambda r: r.engagement.score, reverse=True)
        return results
