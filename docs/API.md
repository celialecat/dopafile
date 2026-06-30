# dopafile -- API Reference

## Python API

### 2-Line Quick Start

```python
from dopafile import DopaFile
result = DopaFile("path/to/content.jpg")
```

### `DopaFile(path, content_type=None, text=None, optimize=True, explain=True)`

Main entry point.  Lazily initialises a singleton `DopaEngine` and runs
the full pipeline.

**Parameters:**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `path` | `str \| Path` | required | Path to the content file |
| `content_type` | `ContentType \| None` | `None` | Inferred from extension if not provided |
| `text` | `str \| None` | `None` | Inline text (creates a temp `.txt` file) |
| `optimize` | `bool` | `True` | Generate optimisation proposals |
| `explain` | `bool` | `True` | Generate explanations |
| `closed_loop` | `bool` | `True` | Render + re-score candidate edits through Tribe V2 and emit a verified improved artefact |

**Returns:** `DopaResult`

---

### `DopaResult`

| Field | Type | Description |
|-------|------|-------------|
| `content_type` | `ContentType` | Detected modality |
| `source_path` | `str` | Path that was analysed |
| `engagement` | `EngagementScore` | Score + metadata |
| `explanations` | `list[ExplanationItem]` | Per-region explanations |
| `proposals` | `list[OptimizationProposal]` | Edit suggestions |
| `improved_path` | `str \| None` | Generated improved file (images/text, closed-loop) |
| `optimized_score` | `float \| None` | Measured score of the improved version |
| `improvement` | `float` (property) | `optimized_score - engagement.score` |

### `EngagementScore`

| Field | Type | Description |
|-------|------|-------------|
| `score` | `float` | 0-100 engagement metric |
| `confidence` | `float` | 0-1, increases with calibration samples |
| `uncertainty` | `float` | Std dev of the raw score |
| `raw_activations` | `np.ndarray \| None` | Full cortical map (20484,) |
| `roi_scores` | `dict[str, float]` | Per-ROI activation |
| `temporal_scores` | `np.ndarray \| None` | Per-timestep scores |

### `ExplanationItem`

| Field | Type | Description |
|-------|------|-------------|
| `region` | `str` | ROI or temporal label |
| `description` | `str` | Human-readable explanation |
| `importance` | `float` | Absolute activation magnitude |

### `OptimizationProposal`

| Field | Type | Description |
|-------|------|-------------|
| `category` | `str` | Edit type (contrast, hook, pacing, ...) |
| `description` | `str` | Detailed suggestion |
| `predicted_delta` | `float` | Score improvement (verified when `measured`, else heuristic estimate) |
| `measured` | `bool` | `True` if the delta was verified by re-scoring a rendered candidate |
| `applied_params` | `dict` | Concrete parameters that realise the edit |
| `details` | `dict` | Implementation-specific metadata |

---

### `DopaEngine`

Full-control interface.

```python
from dopafile import DopaEngine

engine = DopaEngine(
    tribe_repo="facebook/tribev2",
    cache_folder="./cache",
    device="cuda",
    optimize=True,
    explain=True,
)

result = engine.analyse("video.mp4")
score = engine.score_only("photo.png")
ranked = engine.compare(["a.jpg", "b.jpg", "c.jpg"])
```

---

## REST API

Start the server:

```bash
pip install "dopafile[api]"
dopafile-server --port 8000
```

### `GET /health`

Returns `{"status": "ok"}`.

### `GET /`

Serves the web UI.

### `POST /analyse`

Upload a file and receive the full analysis.

```bash
curl -X POST http://localhost:8000/analyse \
  -F "file=@photo.jpg"
```

**Response:**

```json
{
  "content_type": "image",
  "source_path": "/tmp/...",
  "engagement": {
    "score": 72.3,
    "confidence": 0.84,
    "uncertainty": 0.42,
    "roi_scores": {"V1": 0.8, "FFC": 0.3, ...},
    "temporal_scores": null
  },
  "explanations": [
    {"region": "V1", "description": "...", "importance": 0.8}
  ],
  "improved_path": "/cache/optimized/photo_optimized.jpg",
  "optimized_score": 79.6,
  "improvement": 7.3,
  "proposals": [
    {"category": "photometric", "description": "...", "predicted_delta": 7.3,
     "measured": true, "applied_params": {"brightness": 1.15, "contrast": 1.1}, "details": {}}
  ]
}
```

### `POST /score`

Lightweight scoring endpoint.

```bash
curl -X POST http://localhost:8000/score \
  -F "file=@video.mp4"
```

**Response:**

```json
{"score": 68.1, "confidence": 0.72, "uncertainty": 0.51}
```

### `POST /compare`

Rank multiple files by engagement.

```bash
curl -X POST http://localhost:8000/compare \
  -F "files=@a.jpg" -F "files=@b.jpg" -F "files=@c.jpg"
```

**Response:** Array of `DopaResult` objects sorted by score descending.
