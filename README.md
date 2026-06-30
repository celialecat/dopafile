# dopafile

Multimodal brain-response prediction and content optimisation powered by [Tribe V2](https://github.com/facebookresearch/tribev2).

dopafile predicts how strongly a piece of content engages a human brain, then suggests optimised versions expected to increase engagement while preserving the original intent.

## Quick Start

```python
from dopafile import DopaFile

result = DopaFile("path/to/content.jpg")
print(result)
# DopaResult(type=image, score=72.3/100, confidence=0.84, proposals=5)
```

That's it. Two lines.

## Supported Modalities

| Modality | Extensions | Encoder | Use Cases |
|----------|-----------|---------|-----------|
| Image | `.jpg` `.png` `.webp` ... | SigLIP | Social media posts, thumbnails, ads, dating photos, logos, album covers |
| Video | `.mp4` `.avi` `.mkv` ... | Tribe V2 native | YouTube videos, movie trailers, ads, presentations |
| Audio | `.wav` `.mp3` `.flac` ... | CLAP | Songs, podcasts, voiceovers, ad audio |
| Text | `.txt` `.md` | ModernBERT | Marketing copy, dating bios, product descriptions, scripts |

## What You Get

```python
result.engagement.score        # 0-100 engagement prediction
result.engagement.confidence   # 0-1 calibration confidence
result.engagement.roi_scores   # per-brain-region activation
result.engagement.temporal_scores  # per-timestep engagement curve
result.explanations            # why each region responds as it does
result.proposals               # actionable optimisation suggestions
result.improved_path           # generated improved file (images/text)
result.optimized_score         # measured score of the improved version
result.improvement             # optimized_score - original score
```

Proposals carry a `measured` flag: when `True`, the `predicted_delta` is the
*actual* score gain obtained by rendering the edit and re-scoring it through
Tribe V2 (closed-loop), not a heuristic estimate.

## Installation

```bash
pip install -e .
```

With the web API:

```bash
pip install -e ".[api]"
```

With all optional dependencies:

```bash
pip install -e ".[all]"
```

## Advanced Usage

### Full Engine Control

```python
from dopafile import DopaEngine

engine = DopaEngine(
    tribe_repo="facebook/tribev2",
    cache_folder="./cache",
    device="cuda",
)

result = engine.analyse("video.mp4")
score = engine.score_only("photo.png")
ranked = engine.compare(["a.jpg", "b.jpg", "c.jpg"])
```

### Inline Text

```python
from dopafile import DopaFile

result = DopaFile("", text="Check out our new product! Limited time offer.")
```

### Web API

```bash
dopafile-server --port 8000
```

```bash
curl -X POST http://localhost:8000/analyse -F "file=@photo.jpg"
```

Or open `http://localhost:8000` for the web UI.

## Architecture

```
Input → Modality Detection → Content Preparation → Tribe V2 Inference
  → ROI-Weighted Scoring → Explainability → Optimisation → DopaResult
                                                  ↑__________│
                                          closed loop: render candidate
                                          edits and re-score via Tribe V2
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system design, tensor shapes, and deployment strategy.

## Pipeline Details

### Brain-Response Scoring

- Tribe V2 predicts fMRI responses across ~20,484 cortical vertices (fsaverage5 mesh)
- Engagement score is computed as a weighted mean of reward-associated ROIs (OFC, anterior cingulate, subgenual cortex) and attention ROIs (FEF, IPS, FFC, STS)
- Z-score calibration with sigmoid mapping produces a stable 0-100 scale
- Confidence increases with calibration sample count; uncertainty is the running standard deviation

### Optimisation

Two layers per modality:

1. **Heuristic proposals** — fast, interpretable suggestions derived from the
   predicted brain response (always available).
2. **Closed-loop optimisation** (default, `closed_loop=True`) — actually
   *renders* candidate edits and re-scores each through Tribe V2, searching
   the edit space (coordinate-ascent hill-climbing) for the parameters that
   maximise the **measured** engagement score. For images and text it writes
   a verified improved artefact to `result.improved_path`.

- **Images**: photometric search over brightness / contrast / saturation /
  sharpness + centred crop, with a SigLIP semantic-preservation guard
  (optional) that rejects edits drifting from the original content. Plus
  heuristic composition / facial-emphasis / background suggestions.
- **Text**: re-scored, meaning-preserving structural variants (hook-first
  reorder, tightening, CTA) + heuristic wording/readability suggestions.
- **Audio**: pacing, production EQ, hook analysis, temporal engagement dips.
- **Video**: hook strength, thumbnail selection, scene ordering, transitions.

Set `DopaFile(..., closed_loop=False)` for fast, heuristic-only output.

### Explainability

- Per-ROI activation analysis with human-readable templates
- Temporal peak/trough identification
- Early engagement (hook) detection
- **Occlusion-based saliency** (`dopafile.explain.saliency`): gradient-free,
  model-driven attribution that occludes image regions and measures the
  score drop to localise what actually drives engagement
- Extensible to Grad-CAM, Integrated Gradients, SHAP, attention visualisation

## Evaluation Protocol

- Correlation with human preference ratings (Pearson, Spearman)
- Ranking accuracy (Kendall's tau)
- Calibration curves (reliability diagrams)
- Robustness across modalities and content genres
- Consistency of optimisation proposals
- User studies with content creators

See [docs/RESEARCH_ROADMAP.md](docs/RESEARCH_ROADMAP.md) for the full research plan.

## Project Structure

```
dopafile/
├── dopafile/
│   ├── __init__.py          # 2-line API: DopaFile()
│   ├── core/
│   │   ├── engine.py        # DopaEngine orchestrator
│   │   ├── scorer.py        # BrainResponseScorer
│   │   └── types.py         # Data classes
│   ├── encoders/
│   │   ├── base.py          # BaseEncoder ABC + registry
│   │   ├── image.py         # SigLIP encoder
│   │   ├── text.py          # ModernBERT encoder
│   │   ├── audio.py         # CLAP encoder
│   │   └── video.py         # Passthrough (Tribe V2 native)
│   ├── tribe/
│   │   ├── bridge.py        # TribeBridge (Tribe V2 wrapper)
│   │   └── roi.py           # ROI analysis utilities
│   ├── optimization/
│   │   ├── base.py          # BaseOptimizer + OptimizationResult + ScoreFn
│   │   ├── search.py        # Black-box search (hill-climb / random)
│   │   ├── transforms.py    # Semantics-preserving image edits (PIL)
│   │   ├── image_opt.py     # Closed-loop image optimisation
│   │   ├── text_opt.py      # Closed-loop text optimisation
│   │   ├── audio_opt.py     # Audio optimisation
│   │   └── video_opt.py     # Video optimisation
│   ├── explain/
│   │   ├── explainer.py     # ROI + temporal explanations
│   │   └── saliency.py      # Occlusion-based image saliency
│   ├── api/
│   │   └── server.py        # FastAPI server
│   └── web/
│       └── index.html       # Web UI
├── docs/
│   ├── ARCHITECTURE.md      # System design
│   ├── API.md               # API reference
│   ├── RESEARCH_ROADMAP.md  # Research plan + ethics
│   └── diagrams/
│       └── pipeline.mmd     # Mermaid pipeline diagram
├── tests/
│   └── test_dopafile.py     # Unit tests
├── pyproject.toml
└── README.md
```

## Important Notes

- The engagement score is a **model-derived metric**, not a direct measure of dopamine or subjective pleasure.
- Predictions represent the "average subject" from Tribe V2's training data; individual responses will vary.
- Optimisation proposals are directional guidance, not guaranteed improvements.
- This is a **research platform** -- see the ethics discussion in [docs/RESEARCH_ROADMAP.md](docs/RESEARCH_ROADMAP.md).

## License

MIT

## Citation

If you use dopafile in your research, please also cite Tribe V2:

```bibtex
@article{dascoli2026foundation,
  title={A foundation model of vision, audition, and language for in-silico neuroscience},
  author={d'Ascoli, St{\'e}phane and Rapin, J{\'e}r{\'e}my and Benchetrit, Yohann and Brooks, Teon and Begany, Katelyn and Raugel, Jos{\'e}phine and Banville, Hubert and King, Jean-R{\'e}mi},
  journal={arXiv preprint arXiv:2605.04326},
  year={2026}
}
```
