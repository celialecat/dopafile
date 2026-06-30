"""Video optimisation module.

Analyses the per-timestep brain-response predictions and proposes
editing / pacing changes.

Modification categories
-----------------------
  * **Hook** -- the first 3-5 seconds must capture attention; suggest
    front-loading action or a surprising visual.
  * **Pacing / editing rhythm** -- identify sequences where predicted
    engagement drops and suggest cuts or transitions.
  * **Scene ordering** -- recommend re-ordering scenes so the highest-
    engagement scene appears early (hook) with a secondary peak near
    the end (call-to-action).
  * **Thumbnail** -- identify the single frame with maximum predicted
    visual cortex activation as the optimal thumbnail.
  * **Subtitle timing** -- align subtitle appearance with predicted
    attention peaks so text is read at the right moment.
  * **Transitions** -- suggest quicker transitions (cuts > dissolves)
    in low-engagement stretches.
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


class VideoOptimizer(BaseOptimizer):
    """Propose video editing changes based on temporal engagement curve."""

    def propose(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
    ) -> list[OptimizationProposal]:
        proposals: list[OptimizationProposal] = []
        score = engagement.score
        temporal = engagement.temporal_scores

        if temporal is not None and len(temporal) > 2:
            n = len(temporal)

            # Hook analysis: first 20 % of the video.
            hook_end = max(1, n // 5)
            hook_avg = float(np.mean(temporal[:hook_end]))
            overall_avg = float(np.mean(temporal))
            if hook_avg < overall_avg:
                proposals.append(
                    OptimizationProposal(
                        category="hook",
                        description=(
                            f"The first {hook_end} timesteps have below-average "
                            f"predicted engagement ({hook_avg:.2f} vs "
                            f"{overall_avg:.2f}).  Front-load a visually or "
                            f"aurally arresting element to capture attention."
                        ),
                        predicted_delta=6.0,
                        details={"hook_avg": hook_avg, "overall_avg": overall_avg},
                    )
                )

            # Thumbnail: frame with max V1 + FFC activation.
            best_frame = int(np.argmax(temporal))
            proposals.append(
                OptimizationProposal(
                    category="thumbnail",
                    description=(
                        f"Timestep {best_frame} has the highest predicted "
                        f"visual cortex activation.  Extract this frame as "
                        f"the thumbnail."
                    ),
                    predicted_delta=3.0,
                    details={"best_frame": best_frame},
                )
            )

            # Pacing: detect engagement dips.
            mean_t = float(np.mean(temporal))
            std_t = float(np.std(temporal))
            for i in range(1, n - 1):
                if temporal[i] < mean_t - std_t:
                    proposals.append(
                        OptimizationProposal(
                            category="pacing",
                            description=(
                                f"Engagement dip at timestep {i}.  Consider "
                                f"a hard cut, on-screen text, or B-roll "
                                f"insert to re-engage the viewer."
                            ),
                            predicted_delta=2.5,
                            details={"timestep": i, "value": float(temporal[i])},
                        )
                    )
                    if len(proposals) > 8:
                        break

        # Scene ordering.
        if score < 65:
            proposals.append(
                OptimizationProposal(
                    category="scene_ordering",
                    description=(
                        "Consider re-ordering scenes so the most visually "
                        "engaging segment appears in the first 20 % of the "
                        "video, with a secondary peak near the end."
                    ),
                    predicted_delta=4.0,
                )
            )

        # Transitions.
        proposals.append(
            OptimizationProposal(
                category="transitions",
                description=(
                    "In low-engagement stretches, prefer hard cuts over "
                    "dissolves or fades.  Abrupt transitions sustain "
                    "predicted attention better than gradual ones."
                ),
                predicted_delta=1.5,
            )
        )

        proposals.sort(key=lambda p: p.predicted_delta, reverse=True)
        return proposals
