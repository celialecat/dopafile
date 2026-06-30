"""Unit tests for dopafile core modules.

These tests verify the scoring, type detection, optimisation, and
explainability logic without requiring the Tribe V2 model weights
(they use synthetic activations).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dopafile.core.scorer import BrainResponseScorer, CalibrationState
from dopafile.core.types import (
    ContentType,
    DopaResult,
    EngagementScore,
    ExplanationItem,
    detect_content_type,
)
from dopafile.explain.explainer import Explainer
from dopafile.optimization.audio_opt import AudioOptimizer
from dopafile.optimization.image_opt import ImageOptimizer
from dopafile.optimization.search import hill_climb, random_search
from dopafile.optimization.text_opt import TextOptimizer, generate_variants
from dopafile.optimization.transforms import (
    IDENTITY_PARAMS,
    apply_params,
    describe_params,
)
from dopafile.optimization.video_opt import VideoOptimizer

# --- ContentType detection ---


class TestContentTypeDetection:
    def test_image_extensions(self):
        for ext in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
            assert detect_content_type(f"file{ext}") == ContentType.IMAGE

    def test_video_extensions(self):
        for ext in [".mp4", ".avi", ".mkv", ".mov", ".webm"]:
            assert detect_content_type(f"file{ext}") == ContentType.VIDEO

    def test_audio_extensions(self):
        for ext in [".wav", ".mp3", ".flac", ".ogg"]:
            assert detect_content_type(f"file{ext}") == ContentType.AUDIO

    def test_text_extensions(self):
        for ext in [".txt", ".md"]:
            assert detect_content_type(f"file{ext}") == ContentType.TEXT

    def test_unknown_extension(self):
        with pytest.raises(ValueError, match="Unsupported"):
            detect_content_type("file.xyz")


# --- CalibrationState ---


class TestCalibration:
    def test_update_single(self):
        cal = CalibrationState()
        cal.update(5.0)
        assert cal.n == 1
        assert cal.mean == pytest.approx(5.0)

    def test_update_multiple(self):
        cal = CalibrationState()
        for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
            cal.update(v)
        assert cal.n == 5
        assert cal.mean == pytest.approx(3.0)
        assert cal.std > 0

    def test_save_load(self, tmp_path):
        cal = CalibrationState()
        for v in [10.0, 20.0, 30.0]:
            cal.update(v)
        path = tmp_path / "cal.json"
        cal.save(path)
        loaded = CalibrationState.load(path)
        assert loaded.n == cal.n
        assert loaded.mean == pytest.approx(cal.mean)


# --- BrainResponseScorer ---


class TestScorer:
    def test_score_shape(self):
        scorer = BrainResponseScorer()
        activations = np.random.randn(20484).astype(np.float32)
        result = scorer.score(activations)
        assert isinstance(result, EngagementScore)
        assert 0 <= result.score <= 100
        assert 0 <= result.confidence <= 1
        assert result.uncertainty >= 0

    def test_temporal_scores(self):
        scorer = BrainResponseScorer()
        activations = np.random.randn(20484).astype(np.float32)
        temporal = np.random.randn(10, 20484).astype(np.float32)
        result = scorer.score(activations, temporal_activations=temporal)
        assert result.temporal_scores is not None
        assert len(result.temporal_scores) == 10

    def test_confidence_increases(self):
        scorer = BrainResponseScorer()
        acts = np.random.randn(20484).astype(np.float32)
        r1 = scorer.score(acts)
        for _ in range(50):
            scorer.score(np.random.randn(20484).astype(np.float32))
        r2 = scorer.score(acts)
        assert r2.confidence >= r1.confidence


# --- Explainer ---


class TestExplainer:
    def test_roi_explanations(self):
        explainer = Explainer()
        activations = np.random.randn(20484).astype(np.float32)
        roi_scores = {"V1": 0.8, "FFC": -0.3, "OFC": 0.5}
        items = explainer.explain(
            content_type=ContentType.IMAGE,
            activations=activations,
            temporal_activations=None,
            roi_scores=roi_scores,
        )
        assert len(items) == 3
        assert all(isinstance(it, ExplanationItem) for it in items)

    def test_temporal_explanations(self):
        explainer = Explainer()
        activations = np.random.randn(20484).astype(np.float32)
        temporal = np.random.randn(20, 20484).astype(np.float32)
        items = explainer.explain(
            content_type=ContentType.VIDEO,
            activations=activations,
            temporal_activations=temporal,
            roi_scores={"V1": 0.1},
        )
        regions = [it.region for it in items]
        assert "temporal_peak" in regions
        assert "temporal_trough" in regions


# --- Optimisers ---


def _make_engagement(score: float, roi_scores: dict | None = None) -> EngagementScore:
    return EngagementScore(
        score=score,
        confidence=0.8,
        uncertainty=0.5,
        roi_scores=roi_scores or {},
    )


class TestImageOptimizer:
    def test_low_score_proposals(self):
        opt = ImageOptimizer()
        proposals = opt.propose(
            path=Path("test.jpg"),
            engagement=_make_engagement(30.0, {"FFC": -0.5}),
            explanations=[],
        )
        assert len(proposals) > 0
        categories = {p.category for p in proposals}
        assert "contrast" in categories


class TestTextOptimizer:
    def test_proposals_with_long_text(self, tmp_path):
        text = "This is a very long sentence that goes on and on. " * 20
        txt_file = tmp_path / "test.txt"
        txt_file.write_text(text)
        opt = TextOptimizer()
        proposals = opt.propose(
            path=txt_file,
            engagement=_make_engagement(40.0),
            explanations=[],
        )
        assert len(proposals) > 0


class TestAudioOptimizer:
    def test_temporal_proposals(self):
        opt = AudioOptimizer()
        temporal = np.array([0.5, 0.3, -0.5, -0.8, 0.2, 0.6, 0.1])
        engagement = _make_engagement(45.0)
        engagement.temporal_scores = temporal
        proposals = opt.propose(
            path=Path("test.wav"),
            engagement=engagement,
            explanations=[],
        )
        categories = {p.category for p in proposals}
        assert "pacing" in categories or "hook" in categories


class TestVideoOptimizer:
    def test_hook_detection(self):
        opt = VideoOptimizer()
        temporal = np.concatenate([
            np.array([-0.5, -0.3]),
            np.array([0.5, 0.8, 0.6, 0.7, 0.9, 0.4, 0.3, 0.2]),
        ])
        engagement = _make_engagement(55.0)
        engagement.temporal_scores = temporal
        proposals = opt.propose(
            path=Path("test.mp4"),
            engagement=engagement,
            explanations=[],
        )
        categories = {p.category for p in proposals}
        assert "hook" in categories


# --- Image transforms ---


class TestTransforms:
    def test_identity_is_noop(self):
        from PIL import Image

        img = Image.new("RGB", (32, 32), (100, 120, 140))
        out = apply_params(img, dict(IDENTITY_PARAMS))
        assert out.size == img.size
        assert np.array_equal(np.array(out), np.array(img))

    def test_brightness_increases_mean(self):
        from PIL import Image

        img = Image.new("RGB", (32, 32), (100, 100, 100))
        brighter = apply_params(img, {"brightness": 1.5})
        assert np.array(brighter).mean() > np.array(img).mean()

    def test_crop_shrinks_image(self):
        from PIL import Image

        img = Image.new("RGB", (40, 40), (10, 10, 10))
        cropped = apply_params(img, {"crop": 0.2})
        assert cropped.size[0] < 40

    def test_describe_params_lists_changes(self):
        desc = describe_params({"brightness": 1.2, "contrast": 1.0})
        assert any("brightness" in d for d in desc)
        assert not any("contrast" in d for d in desc)


# --- Search strategies ---


class TestSearch:
    def test_hill_climb_finds_optimum(self):
        # Objective peaks when brightness is high.
        def objective(p):
            return -abs(p["brightness"] - 1.3)

        res = hill_climb(
            objective,
            init={"brightness": 1.0},
            bounds={"brightness": (0.75, 1.3)},
            max_evaluations=40,
        )
        assert res.best_params["brightness"] > 1.0
        assert res.best_score >= res.init_score
        assert res.gain >= 0

    def test_random_search_respects_bounds(self):
        def objective(p):
            return p["contrast"]

        res = random_search(
            objective,
            init={"contrast": 1.0},
            bounds={"contrast": (0.8, 1.4)},
            n_evaluations=20,
        )
        assert 0.8 <= res.best_params["contrast"] <= 1.4


# --- Closed-loop image optimisation ---


def _make_test_image(path: Path, color=(60, 60, 60)) -> Path:
    from PIL import Image

    Image.new("RGB", (64, 64), color).save(path)
    return path


class TestImageClosedLoop:
    def test_optimize_generates_improved_image(self, tmp_path):
        img = _make_test_image(tmp_path / "in.png")

        # Synthetic score_fn: brighter image -> higher score.
        def score_fn(p: Path) -> float:
            from PIL import Image

            with Image.open(p) as im:
                return float(np.array(im.convert("RGB")).mean()) / 2.55

        opt = ImageOptimizer(max_evaluations=30)
        result = opt.optimize(
            path=img,
            engagement=_make_engagement(30.0),
            explanations=[],
            score_fn=score_fn,
            work_dir=tmp_path / "opt",
        )
        assert result.improved_path is not None
        assert result.optimized_score > result.baseline_score
        measured = [p for p in result.proposals if p.measured]
        assert measured and measured[0].predicted_delta > 0
        assert Path(result.improved_path).exists()

    def test_optimize_without_score_fn_falls_back(self, tmp_path):
        img = _make_test_image(tmp_path / "in.png")
        opt = ImageOptimizer()
        result = opt.optimize(
            path=img,
            engagement=_make_engagement(40.0),
            explanations=[],
            score_fn=None,
        )
        assert result.improved_path is None
        assert len(result.proposals) > 0


# --- Closed-loop text optimisation ---


class TestTextClosedLoop:
    def test_generate_variants(self):
        text = "First sentence here. Is this interesting? A third statement."
        variants = generate_variants(text)
        assert "original" in variants
        assert len(variants) > 1

    def test_optimize_picks_best_variant(self, tmp_path):
        txt = tmp_path / "in.txt"
        txt.write_text("A long boring intro. Will you keep reading? The end.")

        # Reward text that starts with a question.
        def score_fn(p: Path) -> float:
            t = Path(p).read_text()
            return 80.0 if t.lstrip().startswith("Will you") else 40.0

        opt = TextOptimizer()
        result = opt.optimize(
            path=txt,
            engagement=_make_engagement(40.0),
            explanations=[],
            score_fn=score_fn,
            work_dir=tmp_path / "opt",
        )
        assert result.improved_path is not None
        assert result.optimized_score > result.baseline_score
        assert Path(result.improved_path).read_text().lstrip().startswith("Will you")


# --- Occlusion saliency ---


class TestSaliency:
    def test_occlusion_saliency_shape_and_summary(self, tmp_path):
        from dopafile.explain.saliency import (
            occlusion_saliency,
            saliency_summary,
        )

        img = _make_test_image(tmp_path / "in.png")

        # Score depends on top-left brightness so saliency is non-trivial.
        def score_fn(p: Path) -> float:
            from PIL import Image

            with Image.open(p) as im:
                arr = np.array(im.convert("RGB"))
            return float(arr[:32, :32].mean())

        sal = occlusion_saliency(img, score_fn, tmp_path / "occ", grid=3)
        assert sal.shape == (3, 3)
        summary = saliency_summary(sal)
        assert isinstance(summary, str) and len(summary) > 0


# --- DopaResult repr ---


class TestDopaResult:
    def test_repr(self):
        result = DopaResult(
            content_type=ContentType.IMAGE,
            source_path="test.jpg",
            engagement=_make_engagement(72.3),
        )
        assert "72.3" in repr(result)
        assert "image" in repr(result)
