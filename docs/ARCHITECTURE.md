# dopafile -- Software Architecture

## System Overview

dopafile is a modular multimodal AI system that predicts how strongly a
piece of content engages a human brain, then suggests optimised
versions expected to increase that engagement while preserving the
original intent.

The system is built on **Tribe V2** (Meta), a foundation model that
predicts fMRI brain responses to naturalistic stimuli (video, audio,
text).

---

## High-Level Pipeline

```
Input (image / video / audio / text)
        │
        ▼
┌──────────────────────┐
│ Modality Detection   │  detect_content_type()
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Modality Encoder     │  SigLIP / ModernBERT / CLAP / passthrough
│ (optional embedding) │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Content Preparation  │  Image→Video conversion, event DataFrame
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Tribe V2 Inference   │  TribeBridge.predict()
│ (FmriEncoderModel)   │  → (n_timesteps, 20484) cortical map
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ Brain-Response       │  BrainResponseScorer.score()
│ Scoring              │  → EngagementScore (0-100)
└──────┬───────────────┘
       │
       ├──────────────────┐
       ▼                  ▼
┌──────────────┐  ┌───────────────┐
│ Explainability│  │ Optimisation  │
│ Module       │  │ Module        │
└──────┬───────┘  └──────┬────────┘
       │                 │
       ▼                 ▼
┌──────────────────────────────┐
│         DopaResult           │
│  .engagement  .explanations  │
│  .proposals                  │
└──────────────────────────────┘
```

---

## Module Architecture

### `dopafile/core/`

| File | Responsibility |
|------|---------------|
| `types.py` | Data classes: `ContentType`, `EngagementScore`, `DopaResult`, `ExplanationItem`, `OptimizationProposal` |
| `engine.py` | `DopaEngine` -- orchestrates the full pipeline |
| `scorer.py` | `BrainResponseScorer` -- converts cortical maps to engagement scores using ROI weighting and z-score calibration |

### `dopafile/tribe/`

| File | Responsibility |
|------|---------------|
| `bridge.py` | `TribeBridge` -- loads Tribe V2, converts inputs to events, runs inference, z-score normalises predictions |
| `roi.py` | `ROIAnalyser` -- HCP MMP1.0 parcellation helpers |

### `dopafile/encoders/`

| File | Model | Embed Dim | Justification |
|------|-------|-----------|--------------|
| `image.py` | SigLIP `base-patch16-256` | 768 | Best accuracy/speed on vision-language benchmarks |
| `text.py` | ModernBERT `base` | 768 | Modern encoder with 8k context, Flash Attention, RoPE |
| `audio.py` | CLAP `larger_clap_music_and_speech` | 512 | Joint audio-text space covering music + speech |
| `video.py` | Passthrough | -- | Tribe V2 has its own video encoder |

### `dopafile/optimization/`

| File | Modality | Key Strategies |
|------|----------|---------------|
| `base.py` | All | `BaseOptimizer`, `OptimizationResult`, `ScoreFn`, closed-loop `optimize()` |
| `search.py` | All | Black-box search: coordinate-ascent `hill_climb`, `random_search` |
| `transforms.py` | Image | Semantics-preserving PIL edits (brightness/contrast/colour/sharpness/crop) |
| `image_opt.py` | Image | Closed-loop photometric search + SigLIP semantic guard; heuristic composition/face/background |
| `text_opt.py` | Text | Closed-loop re-scored structural variants (hook-first, tightening, CTA); heuristic wording/readability |
| `audio_opt.py` | Audio | Pacing, production EQ, hook analysis, temporal engagement |
| `video_opt.py` | Video | Hook, thumbnail, scene ordering, transitions, pacing |

The optimiser exposes two layers. `propose()` returns fast heuristic
suggestions. `optimize(score_fn=...)` runs a **closed loop**: it renders
candidate edits, re-scores each through Tribe V2 (with calibration
updates disabled), and searches for the edit that maximises the measured
engagement score. For images and text it writes a verified improved
artefact and returns proposals with `measured=True` deltas. The engine
injects a `score_fn` that re-runs the full Tribe V2 → scorer pipeline.

### `dopafile/explain/`

| File | Responsibility |
|------|---------------|
| `explainer.py` | Per-ROI and temporal explanations with human-readable templates |
| `saliency.py` | Occlusion-based, gradient-free image attribution via the same black-box `score_fn` |

### `dopafile/api/`

| File | Responsibility |
|------|---------------|
| `server.py` | FastAPI endpoints: `/analyse`, `/score`, `/compare`, `/health` |

### `dopafile/web/`

| File | Responsibility |
|------|---------------|
| `index.html` | Single-page web UI with drag-and-drop upload, score display, explanations, proposals |

---

## Key Design Decisions

### 1. Why Tribe V2 as the core?

Tribe V2 is the only publicly available model that predicts voxel-level
fMRI responses to multimodal naturalistic stimuli.  It maps video,
audio, and text into a unified Transformer that outputs ~20k cortical
surface predictions, giving us a direct proxy for neural engagement.

### 2. Why ROI-weighted scoring?

Raw cortical predictions span the entire brain.  Not all regions
contribute equally to subjective engagement.  We weight
reward-associated regions (OFC, anterior cingulate, subgenual cortex)
more heavily than sensory areas, following the neuroscience literature
on reward processing and preference.

### 3. Why z-score calibration?

Tribe V2 predictions are in arbitrary units (predicted BOLD signal).
We normalise via running z-scores mapped through a sigmoid to produce
a stable 0-100 scale.  Confidence increases with the number of samples
the calibration has seen.

### 4. Why separate encoders and Tribe V2?

The encoders (SigLIP, ModernBERT, CLAP) serve two purposes:
(a) standalone embedding for the optimisation module (e.g. computing
semantic similarity between original and proposed edits), and
(b) future extensions where embeddings are fused before Tribe V2.
Currently Tribe V2 runs its own feature extraction pipeline; the
encoders are an architectural hook for modularity.

### 5. Why closed-loop black-box optimisation?

Gradient-based latent optimisation risks adversarial artefacts and
requires a differentiable path through Tribe V2's cached, non-
differentiable feature pipeline. RL requires a training loop. We instead
close the loop with **derivative-free search** (coordinate-ascent
hill-climbing) over a small, interpretable, semantics-preserving edit
space, evaluating each candidate against the real model. This yields
*verified* score gains (not heuristic estimates) while staying fast,
deterministic, and auditable. Heuristic proposals remain available as a
zero-cost fallback (`closed_loop=False`). A SigLIP semantic-preservation
guard keeps edits faithful to the original content, and the architecture
still supports dropping in Bayesian or diffusion-based optimisers later.

---

## Tensor Shapes and Data Flow

| Stage | Shape | Description |
|-------|-------|-------------|
| Input file | varies | Image, video, audio, or text |
| Events DataFrame | `(n_events, ~10 cols)` | Standardised Tribe V2 events |
| Tribe V2 features (internal) | `(B, L, D, T)` | Per-modality features |
| FmriEncoderModel output | `(B, V, T')` | V=20484 vertices, T'=n_output_timesteps |
| Predictions (flattened) | `(n_timesteps, 20484)` | Per-TR cortical map |
| Mean activation | `(20484,)` | Averaged across time |
| ROI scores | `dict[str, float]` | Per-ROI mean |
| Engagement score | `float` | 0-100 |

---

## Deployment Strategy

### Development

```bash
pip install -e ".[dev]"
pytest
```

### Production API

```bash
pip install ".[api]"
dopafile-server --host 0.0.0.0 --port 8000
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install ".[api]"
EXPOSE 8000
CMD ["dopafile-server"]
```

### GPU Inference

Set `device="cuda"` or rely on auto-detection.  Tribe V2 + encoders
require ~8 GB VRAM on a single GPU.
