"""dopafile -- Multimodal brain-response prediction and content optimisation.

Powered by `Tribe V2 <https://github.com/facebookresearch/tribev2>`_, a
foundation model of vision, audition, and language for in-silico
neuroscience.

Quick start (2 lines)::

    from dopafile import DopaFile
    result = DopaFile("path/to/content.jpg")

``result`` is a :class:`DopaResult` containing the predicted engagement
score, per-region explanations, and optimisation proposals.
"""

from __future__ import annotations

from pathlib import Path

from dopafile.core.engine import DopaEngine
from dopafile.core.types import (
    ContentType,
    DopaResult,
    EngagementScore,
    ExplanationItem,
    OptimizationProposal,
    detect_content_type,
)

__version__ = "0.1.0"

# Module-level singleton engine (lazy-initialised).
_engine: DopaEngine | None = None


def _get_engine() -> DopaEngine:
    global _engine
    if _engine is None:
        _engine = DopaEngine()
    return _engine


def DopaFile(
    path: str | Path,
    content_type: ContentType | None = None,
    text: str | None = None,
    optimize: bool = True,
    explain: bool = True,
    closed_loop: bool = True,
) -> DopaResult:
    """Analyse a piece of content in a single call.

    This is the primary user-facing entry point.  It lazily initialises
    a :class:`DopaEngine` singleton, runs the full pipeline (Tribe V2
    brain-response prediction, scoring, explainability, and optimisation),
    and returns a :class:`DopaResult`.

    Parameters
    ----------
    path:
        Path to the content file (image, video, audio, or text).
    content_type:
        If ``None``, inferred from the file extension.
    text:
        Inline text string.  When provided, *path* is ignored and a
        temporary ``.txt`` file is created automatically.
    optimize:
        Whether to generate optimisation proposals.
    explain:
        Whether to generate explanations.
    closed_loop:
        When ``True`` (default), the optimiser renders candidate edits
        and re-scores them through Tribe V2, returning verified
        (``measured``) deltas and, for images/text, a generated improved
        artefact at ``result.improved_path``.  Set to ``False`` for
        fast, heuristic-only suggestions.

    Returns
    -------
    DopaResult
        Contains ``engagement`` (score, confidence, uncertainty),
        ``explanations``, and ``proposals``.

    Examples
    --------
    >>> from dopafile import DopaFile
    >>> result = DopaFile("photo.jpg")
    >>> print(result.engagement.score)
    72.3
    >>> for p in result.proposals:
    ...     print(p.category, p.description)
    """
    engine = _get_engine()
    engine._optimize = optimize
    engine._explain = explain
    engine._closed_loop = closed_loop
    if text is not None:
        return engine.analyse(path="", text=text)
    return engine.analyse(path=path, content_type=content_type)


__all__ = [
    "DopaFile",
    "DopaEngine",
    "DopaResult",
    "EngagementScore",
    "ExplanationItem",
    "OptimizationProposal",
    "ContentType",
    "detect_content_type",
    "__version__",
]
