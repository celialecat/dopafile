"""FastAPI web server for the dopafile pipeline.

Endpoints
---------
  POST /analyse          -- upload a file and get the full DopaResult.
  POST /score            -- upload a file and get only the engagement score.
  POST /compare          -- upload multiple files and rank them by score.
  GET  /health           -- readiness probe.
  GET  /                 -- serve the web UI.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return super().default(obj)


def _result_to_dict(result) -> dict:
    """Serialise a DopaResult to a JSON-safe dict."""
    return {
        "content_type": result.content_type.value,
        "source_path": result.source_path,
        "improved_path": result.improved_path,
        "optimized_score": result.optimized_score,
        "improvement": result.improvement,
        "engagement": {
            "score": result.engagement.score,
            "confidence": result.engagement.confidence,
            "uncertainty": result.engagement.uncertainty,
            "roi_scores": result.engagement.roi_scores,
            "temporal_scores": (
                result.engagement.temporal_scores.tolist()
                if result.engagement.temporal_scores is not None
                else None
            ),
        },
        "explanations": [
            {
                "region": e.region,
                "description": e.description,
                "importance": e.importance,
            }
            for e in result.explanations
        ],
        "proposals": [
            {
                "category": p.category,
                "description": p.description,
                "predicted_delta": p.predicted_delta,
                "measured": p.measured,
                "applied_params": p.applied_params,
                "details": p.details,
            }
            for p in result.proposals
        ],
    }


def create_app(
    tribe_repo: str = "facebook/tribev2",
    cache_folder: str = "./dopafile_cache",
    device: str = "auto",
):
    """Create and return the FastAPI application.

    Parameters mirror :class:`dopafile.core.engine.DopaEngine`.
    """
    from fastapi import FastAPI, File, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse

    from dopafile.core.engine import DopaEngine

    app = FastAPI(
        title="dopafile",
        description="Multimodal brain-response prediction and content optimisation",
        version="0.1.0",
    )

    engine = DopaEngine(
        tribe_repo=tribe_repo,
        cache_folder=cache_folder,
        device=device,
    )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = Path(__file__).parent.parent / "web" / "index.html"
        if html_path.exists():
            return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>dopafile</h1><p>Web UI not found.</p>")

    @app.post("/analyse")
    async def analyse(file: UploadFile = File(...)):
        suffix = Path(file.filename or "upload").suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        result = engine.analyse(tmp_path)
        return JSONResponse(
            content=_result_to_dict(result),
            media_type="application/json",
        )

    @app.post("/score")
    async def score(file: UploadFile = File(...)):
        suffix = Path(file.filename or "upload").suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        engagement = engine.score_only(tmp_path)
        return JSONResponse(
            content={
                "score": engagement.score,
                "confidence": engagement.confidence,
                "uncertainty": engagement.uncertainty,
            }
        )

    @app.post("/compare")
    async def compare(files: list[UploadFile] = File(...)):
        paths: list[str | Path] = []
        for f in files:
            suffix = Path(f.filename or "upload").suffix
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                content = await f.read()
                tmp.write(content)
                paths.append(tmp.name)

        results = engine.compare(paths)
        return JSONResponse(
            content=[_result_to_dict(r) for r in results],
        )

    return app


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    tribe_repo: str = "facebook/tribev2",
    cache_folder: str = "./dopafile_cache",
    device: str = "auto",
) -> None:
    """Start the dopafile web server."""
    import uvicorn

    app = create_app(tribe_repo=tribe_repo, cache_folder=cache_folder, device=device)
    uvicorn.run(app, host=host, port=port)
