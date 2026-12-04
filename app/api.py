"""FastAPI backend serving multimodal content authenticity verification and history."""

from __future__ import annotations

import base64
import io
import logging
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.database import VerificationDB
from modules.config import load_config
from modules.pipeline import ContentVerificationPipeline

logger = logging.getLogger("app.api")

app = FastAPI(
    title="Multimodal Content Authenticity API",
    version="0.1.0",
    description="Verifies image + optional caption authenticity across CLIP, ELA, metadata, RoBERTa, FAISS/RAG, Grad-CAM, and calibrated fusion.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_pipeline() -> ContentVerificationPipeline:
    """Return a lazily cached pipeline singleton shared across requests."""
    return ContentVerificationPipeline(config=load_config())


@lru_cache(maxsize=1)
def get_db() -> VerificationDB:
    """Return a lazily cached SQLite verification database helper."""
    return VerificationDB(config=load_config())


def _pil_to_b64_png(img: Image.Image | None) -> str | None:
    """Encode a PIL image to a base64 PNG string for JSON transport."""
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint reporting service status and SQLite log count."""
    cfg = load_config()
    db = get_db()
    return {
        "status": "ok",
        "backbone": cfg.get("image_detector", {}).get("model_name", "ViT-B-32"),
        "device": cfg.get("runtime", {}).get("device", "cpu"),
        "db_records": db.count(),
    }


@app.post("/verify")
async def verify_endpoint(
    file: UploadFile = File(...),
    caption: str | None = Form(default=None),
    include_gradcam: bool = Form(default=True),
) -> dict[str, Any]:
    """Verify an uploaded image plus optional caption and log results to SQLite."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Validate image bytes before running heavy models
    try:
        with Image.open(io.BytesIO(raw_bytes)) as test_img:
            test_img.verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    pipeline = get_pipeline()

    # Preserve raw file bytes (EXIF & C2PA JUMBF) via temporary file on disk
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_img_path = Path(tmpdir) / f"upload{suffix}"
        temp_img_path.write_bytes(raw_bytes)
        result = pipeline.verify(
            image=temp_img_path,
            caption=caption,
            filename=file.filename or f"upload{suffix}",
            include_gradcam=include_gradcam,
            log_to_db=True,
        )

    visuals = result.pop("visuals", {})
    result["visuals_b64"] = {
        "ela_png_b64": _pil_to_b64_png(visuals.get("ela_image")),
        "gradcam_png_b64": _pil_to_b64_png(visuals.get("gradcam_overlay")),
    }
    return result


@app.get("/history")
def history_endpoint(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    """Return recent verification history entries from SQLite."""
    db = get_db()
    records = db.get_recent(limit=limit)
    return {"count": len(records), "records": records}


@app.get("/history/{record_id}")
def history_detail_endpoint(record_id: int) -> dict[str, Any]:
    """Fetch a single logged verification entry by primary key ID."""
    record = get_db().get_by_id(record_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found.")
    return record
