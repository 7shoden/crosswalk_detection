"""FastAPI Web UI for Pedestrian Detection & Crosswalk Occupancy AI."""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .config import (
    DATASET_ROOT,
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    EVAL_METRICS_PATH,
    MODEL_PATH,
)
from .crosswalk_analyzer import CrosswalkAnalyzer

STATIC_DIR = Path(__file__).resolve().parent / "static"

analyzer: CrosswalkAnalyzer | None = None
sample_map: dict[str, dict[str, Any]] = {}


def _build_samples() -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}

    def find_first(split: str, prefix: str, want_pos: bool, skip: int = 0) -> Path | None:
        img_dir = DATASET_ROOT / split / "images"
        lbl_dir = DATASET_ROOT / split / "labels"
        if not img_dir.exists():
            return None
        matches = []
        for img_p in sorted(img_dir.glob(f"{prefix}*")):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            has_ped = lbl_p.exists() and bool(lbl_p.read_text(encoding="utf-8").strip())
            if has_ped == want_pos:
                matches.append(img_p)
        return matches[skip] if len(matches) > skip else None

    specs = [
        ("kitti_occ_1", "KITTI — Piétons (Route)", "test", "kt_", True, 0, "OCCUPE"),
        ("kitti_empty_1", "KITTI — Route vide", "test", "kt_", False, 0, "VIDE"),
        ("pf_occ_1", "Penn-Fudan — Passage piéton", "test", "pf_", True, 0, "OCCUPE"),
        ("bristol_occ_1", "Bristol — Piétons", "test", "br_", True, 0, "OCCUPE"),
        ("bristol_empty_1", "Bristol — Rue vide", "test", "br_", False, 0, "VIDE"),
        ("kitti_hard_1", "KITTI Hard — Occlus/Lointains", "test_hard", "kt_", True, 0, "OCCUPE"),
    ]
    for sid, label, split, prefix, want_pos, skip, gt in specs:
        p = find_first(split, prefix, want_pos, skip)
        if p is not None:
            catalog[sid] = {
                "id": sid,
                "label": label,
                "split": split,
                "ground_truth": gt,
                "path": str(p),
                "filename": p.name,
            }
    return catalog


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global analyzer, sample_map
    analyzer = CrosswalkAnalyzer(model_path=MODEL_PATH, imgsz=DEFAULT_IMGSZ, device="cpu")
    sample_map = _build_samples()
    yield


app = FastAPI(
    title="Pedestrian & Crosswalk Occupancy AI",
    lifespan=lifespan,
)


def _encode_jpeg_data_url(image_bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode annotated image as JPEG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.get("/")
async def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(str(html_path))


@app.get("/api/metrics")
async def get_metrics():
    if not EVAL_METRICS_PATH.exists():
        return JSONResponse({"available": False, "recommended_conf": DEFAULT_CONF})
    data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
    data["available"] = True
    return JSONResponse(data)


@app.get("/api/samples")
async def get_samples():
    return [
        {
            "id": v["id"],
            "label": v["label"],
            "split": v["split"],
            "ground_truth": v["ground_truth"],
            "filename": v["filename"],
        }
        for v in sample_map.values()
    ]


@app.post("/api/predict")
async def predict(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    conf: float = Form(default=DEFAULT_CONF),
    use_roi: bool = Form(default=False),
):
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Analyzer not initialized.")

    conf = max(0.05, min(0.95, float(conf)))

    if file is not None and file.filename:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
        source_name = file.filename
    elif sample_id:
        meta = sample_map.get(sample_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
        image_bgr = cv2.imread(meta["path"])
        if image_bgr is None:
            raise HTTPException(status_code=500, detail=f"Failed to read sample image: {sample_id}")
        source_name = meta["filename"]
    else:
        raise HTTPException(status_code=400, detail="Provide either an image 'file' or 'sample_id'.")

    annotated, result = analyzer.analyze_bgr(image_bgr, conf=conf, use_roi=use_roi)
    result["source_name"] = source_name
    result["annotated_image_b64"] = _encode_jpeg_data_url(annotated)
    return JSONResponse(result)
