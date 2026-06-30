"""Deterministic, semantics-preserving image transforms.

These are the *actuators* the closed-loop image optimiser searches over.
Every transform is a low-level photometric or geometric adjustment that
preserves the subject and content of the image (it never adds, removes,
or hallucinates objects), so the optimiser can raise the predicted
engagement score without changing what the image depicts.

The parameter space is a small dictionary of multipliers:

    {"brightness": 1.0, "contrast": 1.0, "color": 1.0, "sharpness": 1.0}

with an optional ``crop`` fraction in ``[0, 0.3]`` that performs a
centred crop (rule-of-thirds tightening).  A value of ``1.0`` (or ``0.0``
for ``crop``) is the identity, so the identity parameter set reproduces
the original image exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image as PILImage

# Default search bounds for each enhancement multiplier.
ENHANCEMENT_PARAMS: tuple[str, ...] = ("brightness", "contrast", "color", "sharpness")
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "brightness": (0.75, 1.3),
    "contrast": (0.8, 1.4),
    "color": (0.7, 1.5),
    "sharpness": (0.5, 2.0),
    "crop": (0.0, 0.25),
}

IDENTITY_PARAMS: dict[str, float] = {
    "brightness": 1.0,
    "contrast": 1.0,
    "color": 1.0,
    "sharpness": 1.0,
    "crop": 0.0,
}


def apply_params(img: "PILImage.Image", params: dict[str, float]) -> "PILImage.Image":
    """Return a new image with *params* applied.

    Unknown keys are ignored; missing keys fall back to the identity.
    """
    from PIL import ImageEnhance

    out = img.convert("RGB")

    crop = float(params.get("crop", 0.0))
    if crop > 1e-3:
        w, h = out.size
        dx = int(w * crop / 2)
        dy = int(h * crop / 2)
        box = (dx, dy, w - dx, h - dy)
        if box[2] > box[0] and box[3] > box[1]:
            out = out.crop(box)

    enhancers = {
        "brightness": ImageEnhance.Brightness,
        "contrast": ImageEnhance.Contrast,
        "color": ImageEnhance.Color,
        "sharpness": ImageEnhance.Sharpness,
    }
    for name, enhancer_cls in enhancers.items():
        factor = float(params.get(name, 1.0))
        if abs(factor - 1.0) > 1e-3:
            out = enhancer_cls(out).enhance(factor)
    return out


def render_to_file(
    src: Path,
    params: dict[str, float],
    dst: Path,
) -> Path:
    """Apply *params* to the image at *src* and write the result to *dst*."""
    from PIL import Image

    with Image.open(src) as img:
        edited = apply_params(img, params)
        dst.parent.mkdir(parents=True, exist_ok=True)
        edited.save(dst)
    return dst


def describe_params(params: dict[str, float]) -> list[str]:
    """Human-readable summary of the non-identity adjustments in *params*."""
    parts: list[str] = []
    for name in ENHANCEMENT_PARAMS:
        factor = float(params.get(name, 1.0))
        if abs(factor - 1.0) > 1e-3:
            pct = (factor - 1.0) * 100.0
            parts.append(f"{name} {pct:+.0f}%")
    crop = float(params.get("crop", 0.0))
    if crop > 1e-3:
        parts.append(f"centre crop {crop * 100:.0f}%")
    return parts
