"""Base optimisation interface and registry.

Optimisation strategies investigated
-------------------------------------
1. **Gradient-based latent optimisation** -- compute gradients of the
   engagement score w.r.t. the latent embedding and step in the
   direction of increasing score.  Fast and differentiable but can
   produce adversarial artefacts if not regularised.

2. **Bayesian optimisation** -- model the score as a Gaussian process
   over a parameterised edit space (brightness, contrast, crop, …);
   iteratively select the edit expected to improve the score most.
   Sample-efficient but slow for high-dimensional edit spaces.

3. **Evolutionary / genetic search** -- maintain a population of
   candidate edits; select, crossover, and mutate.  Black-box and
   parallelisable but requires many evaluations.

4. **Reinforcement learning** -- train an RL agent whose reward is the
   engagement delta.  Powerful for sequential editing (video) but
   requires a training phase.

5. **Diffusion-based editing** -- use an instruction-following
   diffusion model (e.g. InstructPix2Pix) to regenerate content
   conditioned on textual edit instructions derived from
   explanations.  High-quality but expensive and non-deterministic.

Recommendation
--------------
For the v1 pipeline we use a **heuristic rule-based** approach per
modality (fast, interpretable, deterministic) combined with an
optional **Bayesian optimisation** pass for continuous parameters
(brightness, contrast, saturation).  This balances speed with quality
and avoids the training overhead of RL or the adversarial risks of
unconstrained gradient optimisation.

Future versions should experiment with diffusion-based editing for
images and RL for video pacing.
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from dopafile.core.types import (
    ContentType,
    EngagementScore,
    ExplanationItem,
    OptimizationProposal,
)

# A ScoreFn maps a content path to its engagement score in [0, 100].
# The engine injects one that runs the full Tribe V2 pipeline (with
# calibration updates disabled) so optimisers can evaluate candidate
# edits against the real brain model.
ScoreFn = Callable[[Path], float]


@dataclass
class OptimizationResult:
    """Outcome of an optimisation pass.

    Attributes
    ----------
    proposals:
        Suggested edits, sorted by expected impact (descending).
    improved_path:
        Path to a generated improved artefact, when the modality
        supports closed-loop regeneration (currently images and text).
    baseline_score:
        Engagement score of the original content.
    optimized_score:
        Measured engagement score of ``improved_path``.  ``None`` when no
        artefact was generated (e.g. heuristic-only modalities).
    """

    proposals: list[OptimizationProposal] = field(default_factory=list)
    improved_path: str | None = None
    baseline_score: float | None = None
    optimized_score: float | None = None


class BaseOptimizer(abc.ABC):
    """Per-modality optimiser that proposes content edits."""

    @abc.abstractmethod
    def propose(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
    ) -> list[OptimizationProposal]:
        """Generate heuristic improvement proposals (no re-scoring).

        Parameters
        ----------
        path:
            Path to the original content.
        engagement:
            Current engagement score and metadata.
        explanations:
            Explanations from the explainability module.

        Returns
        -------
        List of proposals sorted by expected impact (descending).
        """

    def optimize(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
        score_fn: ScoreFn | None = None,
        work_dir: Path | None = None,
    ) -> OptimizationResult:
        """Run a (closed-loop when possible) optimisation pass.

        The default implementation simply wraps :meth:`propose` and
        performs no re-scoring.  Modalities that support generating
        improved artefacts (images, text) override this to search the
        edit space with *score_fn* and return verified, ``measured``
        deltas plus an ``improved_path``.
        """
        proposals = self.propose(path, engagement, explanations)
        return OptimizationResult(
            proposals=proposals,
            baseline_score=engagement.score,
        )


def get_optimizer(content_type: ContentType) -> BaseOptimizer:
    """Return the default optimiser for *content_type*."""
    if content_type == ContentType.IMAGE:
        from dopafile.optimization.image_opt import ImageOptimizer

        return ImageOptimizer()
    if content_type == ContentType.TEXT:
        from dopafile.optimization.text_opt import TextOptimizer

        return TextOptimizer()
    if content_type == ContentType.AUDIO:
        from dopafile.optimization.audio_opt import AudioOptimizer

        return AudioOptimizer()
    if content_type == ContentType.VIDEO:
        from dopafile.optimization.video_opt import VideoOptimizer

        return VideoOptimizer()
    raise ValueError(f"No optimiser for {content_type}")
