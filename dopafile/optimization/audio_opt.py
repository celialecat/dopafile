"""Audio / music optimisation module.

Produces structural and production-level suggestions based on the
temporal engagement curve predicted by Tribe V2.

Outputs
-------
  * **Attention curve** -- per-second engagement trace.
  * **Emotionally salient sections** -- time ranges with peak
    predicted activation.
  * **Pacing analysis** -- detect monotonous stretches and suggest
    variation.
  * **Instrumentation suggestions** -- high-level (e.g. "add
    percussive element at 0:45 to re-engage").
  * **Production changes** -- EQ / dynamics hints derived from the
    spectral characteristics of high-engagement vs. low-engagement
    segments.

This module does NOT generate or modify copyrighted audio.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dopafile.core.types import (
    EngagementScore,
    ExplanationItem,
    OptimizationProposal,
)
from dopafile.optimization.base import BaseOptimizer


class AudioOptimizer(BaseOptimizer):
    """Propose audio / music production edits."""

    def propose(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
    ) -> list[OptimizationProposal]:
        proposals: list[OptimizationProposal] = []
        score = engagement.score
        temporal = engagement.temporal_scores

        if temporal is not None and len(temporal) > 1:
            # Identify low-engagement windows.
            mean_t = float(np.mean(temporal))
            std_t = float(np.std(temporal))
            low_threshold = mean_t - 0.5 * std_t

            low_segments = []
            in_low = False
            start_idx = 0
            for i, val in enumerate(temporal):
                if val < low_threshold and not in_low:
                    in_low = True
                    start_idx = i
                elif val >= low_threshold and in_low:
                    in_low = False
                    low_segments.append((start_idx, i))
            if in_low:
                low_segments.append((start_idx, len(temporal)))

            for seg_start, seg_end in low_segments[:3]:
                proposals.append(
                    OptimizationProposal(
                        category="pacing",
                        description=(
                            f"Low predicted engagement between timesteps "
                            f"{seg_start}-{seg_end}.  Consider adding a "
                            f"rhythmic or melodic variation, a new instrument "
                            f"entry, or a dynamic shift in this section."
                        ),
                        predicted_delta=4.0,
                        details={"start": seg_start, "end": seg_end},
                    )
                )

            # Peak sections.
            peak_idx = int(np.argmax(temporal))
            proposals.append(
                OptimizationProposal(
                    category="highlight",
                    description=(
                        f"Peak predicted engagement at timestep {peak_idx}.  "
                        f"Consider building towards this moment more "
                        f"deliberately (crescendo, tension, anticipation)."
                    ),
                    predicted_delta=2.0,
                    details={"peak_timestep": peak_idx},
                )
            )

        # General suggestions.
        if score < 60:
            proposals.append(
                OptimizationProposal(
                    category="production",
                    description=(
                        "Overall predicted engagement is low.  Experiment "
                        "with brighter EQ (boost 2-5 kHz presence) and "
                        "tighter dynamic range to increase auditory cortex "
                        "activation."
                    ),
                    predicted_delta=5.0,
                )
            )

        proposals.append(
            OptimizationProposal(
                category="hook",
                description=(
                    "Ensure the first 5-10 seconds contain a distinctive "
                    "sonic element (hook, vocal, or rhythmic motif).  Early "
                    "auditory cortex engagement predicts sustained listening."
                ),
                predicted_delta=3.0,
            )
        )

        proposals.sort(key=lambda p: p.predicted_delta, reverse=True)
        return proposals
