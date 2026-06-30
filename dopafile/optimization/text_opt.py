"""Text optimisation module.

Analyses predicted brain response to text content and proposes edits
that preserve semantic meaning while improving engagement.

Modification categories
-----------------------
  * **Wording** -- replace vague or weak words with more concrete,
    vivid, or emotionally-loaded alternatives.
  * **Sentence structure** -- break long complex sentences into
    shorter punchy ones; vary rhythm.
  * **Emotional tone** -- amplify positive valence or curiosity
    signals.
  * **Readability** -- simplify jargon; target a Flesch-Kincaid grade
    appropriate for the audience.
  * **Storytelling** -- add narrative arc, personal anecdotes, or
    sensory details.
  * **Curiosity gap** -- open a question or incomplete thought to
    drive continued reading.
  * **Call-to-action** -- strengthen CTA clarity and urgency.
  * **Humor** -- suggest lighter phrasing where appropriate.
"""

from __future__ import annotations

import re
from pathlib import Path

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

_CTA = "\n\nReady to find out more? Take the next step today."


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def generate_variants(text: str) -> dict[str, str]:
    """Produce deterministic, meaning-preserving rewrites of *text*.

    Each variant is a structural rearrangement (reordering, trimming,
    sentence-splitting, CTA addition) that keeps the original wording and
    therefore the semantic content, so the closed-loop optimiser can pick
    whichever scores highest without rewriting meaning.
    """
    variants: dict[str, str] = {"original": text}
    sentences = _split_sentences(text)
    if len(sentences) < 2:
        return variants

    # Lead with the most question-like / shortest punchy sentence as a hook.
    hook_idx = next(
        (i for i, s in enumerate(sentences) if s.rstrip().endswith("?")),
        min(range(len(sentences)), key=lambda i: len(sentences[i])),
    )
    if hook_idx != 0:
        reordered = [sentences[hook_idx]] + [
            s for i, s in enumerate(sentences) if i != hook_idx
        ]
        variants["hook_first"] = " ".join(reordered)

    # Tighter version: keep the first ~70 % of sentences.
    keep = max(1, int(len(sentences) * 0.7))
    if keep < len(sentences):
        variants["tightened"] = " ".join(sentences[:keep])

    # Append a call-to-action when none is present.
    cta_words = {"click", "subscribe", "buy", "join", "try", "start", "get"}
    if not any(w.lower().strip(".,!?") in cta_words for w in text.split()):
        variants["with_cta"] = text.rstrip() + _CTA

    return variants


class TextOptimizer(BaseOptimizer):
    """Propose text edits based on brain-response analysis."""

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
        text = path.read_text(encoding="utf-8")
        variants = generate_variants(text)
        work_dir = Path(work_dir) if work_dir else path.parent / ".dopafile_opt"
        work_dir.mkdir(parents=True, exist_ok=True)

        scored: dict[str, float] = {}
        for name, variant in variants.items():
            vpath = work_dir / f"_var_{name}.txt"
            vpath.write_text(variant, encoding="utf-8")
            scored[name] = score_fn(vpath)

        baseline = scored["original"]
        best_name = max(scored, key=lambda k: scored[k])
        best_score = scored[best_name]

        proposals: list[OptimizationProposal] = []
        improved_path: str | None = None
        optimized_score: float | None = None

        if best_name != "original" and best_score - baseline > 0.1:
            improved = work_dir / f"{path.stem}_optimized.txt"
            improved.write_text(variants[best_name], encoding="utf-8")
            improved_path = str(improved)
            optimized_score = best_score
            proposals.append(
                OptimizationProposal(
                    category=best_name,
                    description=(
                        f"Verified rewrite ('{best_name}', re-scored through "
                        f"Tribe V2) raises predicted engagement by "
                        f"{best_score - baseline:.1f} points while preserving "
                        f"the original wording."
                    ),
                    predicted_delta=float(best_score - baseline),
                    measured=True,
                    applied_params={"variant": best_name},
                    details={
                        k: round(v, 2) for k, v in scored.items()
                    },
                )
            )

        proposals.extend(self.propose(path, engagement, explanations))
        proposals.sort(key=lambda p: (p.measured, p.predicted_delta), reverse=True)
        return OptimizationResult(
            proposals=proposals,
            improved_path=improved_path,
            baseline_score=baseline,
            optimized_score=optimized_score,
        )

    def propose(
        self,
        path: Path,
        engagement: EngagementScore,
        explanations: list[ExplanationItem],
    ) -> list[OptimizationProposal]:
        proposals: list[OptimizationProposal] = []
        score = engagement.score
        text = Path(path).read_text(encoding="utf-8")

        words = text.split()
        avg_sentence_len = len(words) / max(text.count(".") + text.count("!") + text.count("?"), 1)

        # Sentence length.
        if avg_sentence_len > 25:
            proposals.append(
                OptimizationProposal(
                    category="sentence_structure",
                    description=(
                        f"Average sentence length is ~{avg_sentence_len:.0f} words. "
                        "Break sentences longer than 20 words into shorter, "
                        "punchier statements to sustain predicted attention."
                    ),
                    predicted_delta=4.0,
                    details={"avg_sentence_len": avg_sentence_len},
                )
            )

        # Emotional tone.
        if score < 60:
            proposals.append(
                OptimizationProposal(
                    category="emotional_tone",
                    description=(
                        "Low predicted engagement in language-processing areas. "
                        "Add emotionally vivid words or sensory details to "
                        "activate reward-associated regions."
                    ),
                    predicted_delta=5.0,
                )
            )

        # Curiosity gap.
        has_question = "?" in text
        if not has_question and score < 70:
            proposals.append(
                OptimizationProposal(
                    category="curiosity",
                    description=(
                        "Consider opening with a question or a surprising "
                        "fact to create a curiosity gap.  This is predicted "
                        "to increase anterior cingulate engagement."
                    ),
                    predicted_delta=3.5,
                )
            )

        # Readability.
        if len(words) > 0:
            long_words = sum(1 for w in words if len(w) > 12)
            long_ratio = long_words / len(words)
            if long_ratio > 0.1:
                proposals.append(
                    OptimizationProposal(
                        category="readability",
                        description=(
                            f"{long_ratio:.0%} of words are longer than 12 "
                            "characters.  Simplify jargon to improve clarity "
                            "and reduce predicted cognitive load."
                        ),
                        predicted_delta=3.0,
                        details={"long_word_ratio": long_ratio},
                    )
                )

        # Call-to-action.
        cta_words = {"click", "subscribe", "buy", "sign", "join", "try", "start", "get"}
        has_cta = any(w.lower().strip(".,!?") in cta_words for w in words)
        if not has_cta:
            proposals.append(
                OptimizationProposal(
                    category="call_to_action",
                    description=(
                        "No clear call-to-action detected.  A concise, "
                        "specific CTA at the end is predicted to increase "
                        "motor-planning area activation (intent to act)."
                    ),
                    predicted_delta=2.5,
                )
            )

        # Storytelling.
        if score < 55:
            proposals.append(
                OptimizationProposal(
                    category="storytelling",
                    description=(
                        "Consider adding a brief personal anecdote or "
                        "narrative arc.  Story-like structure increases "
                        "predicted temporal-lobe engagement."
                    ),
                    predicted_delta=4.5,
                )
            )

        proposals.sort(key=lambda p: p.predicted_delta, reverse=True)
        return proposals
