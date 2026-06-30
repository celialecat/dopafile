"""Occlusion-based saliency for images.

This is a *model-driven* attribution method (unlike the ROI-template
explanations, which describe the brain response in aggregate).  It
answers the question "which spatial regions of the image actually drive
the predicted engagement?" by systematically occluding patches and
measuring how much the engagement score drops.

It is deliberately gradient-free: it only needs the same black-box
``score_fn`` used by the optimiser, so it works end-to-end through Tribe
V2 without backpropagating through the (non-differentiable, cached)
feature pipeline.  This is the same family as RISE / occlusion-sensitivity
maps and is a robust, model-agnostic complement to Grad-CAM / Integrated
Gradients (which are documented in :mod:`dopafile.explain.explainer` as
options when a fully differentiable path is available).

Because every patch costs one Tribe V2 forward pass, the grid is kept
coarse by default (``grid=4`` -> 16 evaluations).  It is therefore
opt-in and not run on the default fast path.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

ScoreFn = Callable[[Path], float]


def occlusion_saliency(
    image_path: Path,
    score_fn: ScoreFn,
    work_dir: Path,
    grid: int = 4,
    occlusion_color: tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """Compute a ``(grid, grid)`` saliency map via occlusion sensitivity.

    Each cell value is ``baseline_score - score_with_cell_occluded``;
    higher means occluding that region hurts engagement more, i.e. the
    region is more important.

    Parameters
    ----------
    image_path:
        Path to the source image.
    score_fn:
        Black-box engagement scorer (full Tribe V2 pipeline).
    work_dir:
        Directory for temporary occluded renders.
    grid:
        Number of cells per side.
    occlusion_color:
        RGB colour of the occluding patch.
    """
    from PIL import Image, ImageDraw

    image_path = Path(image_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    occ_path = work_dir / "_occ.png"

    with Image.open(image_path) as im:
        base = im.convert("RGB")
        w, h = base.size

    baseline = score_fn(image_path)
    saliency = np.zeros((grid, grid), dtype=np.float32)
    cw, ch = w / grid, h / grid

    for r in range(grid):
        for c in range(grid):
            occluded = base.copy()
            draw = ImageDraw.Draw(occluded)
            box = (int(c * cw), int(r * ch), int((c + 1) * cw), int((r + 1) * ch))
            draw.rectangle(box, fill=occlusion_color)
            occluded.save(occ_path)
            saliency[r, c] = baseline - score_fn(occ_path)

    return saliency


def saliency_summary(saliency: np.ndarray) -> str:
    """Human-readable description of the most/least important regions."""
    grid = saliency.shape[0]
    _rmax, _cmax = np.unravel_index(int(np.argmax(saliency)), saliency.shape)
    _rmin, _cmin = np.unravel_index(int(np.argmin(saliency)), saliency.shape)
    rmax, cmax = int(_rmax), int(_cmax)
    rmin, cmin = int(_rmin), int(_cmin)

    def _name(r: int, c: int) -> str:
        vert = ("top", "middle", "bottom")[min(2, int(r * 3 / grid))]
        horiz = ("left", "centre", "right")[min(2, int(c * 3 / grid))]
        return f"{vert}-{horiz}"

    return (
        f"The {_name(rmax, cmax)} region contributes most to predicted "
        f"engagement (occluding it drops the score by "
        f"{saliency[rmax, cmax]:.1f}). The {_name(rmin, cmin)} region "
        f"contributes least and could be simplified or recomposed."
    )
