from __future__ import annotations

import base64
import json
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException

from app.schemas import VisionAnalyzeRequest
from src.cv.fusion import (
    VISION_EVAL_PATH,
    analyze_frame,
    generate_demo_onboard_frame,
    run_vision_ablation_benchmark,
)

router = APIRouter(prefix="/api/vision", tags=["Computer Vision & Fusion"])


def _decode_base64_image(b64_str: str) -> np.ndarray:
    raw = b64_str.split(",", 1)[-1].strip()
    try:
        data = base64.b64decode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {exc}") from exc
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode PNG/JPEG image bytes")
    return img


@router.post("/analyze")
def vision_analyze(payload: VisionAnalyzeRequest) -> dict[str, Any]:
    prev_frame: np.ndarray | None = None
    source_meta: dict[str, Any] = {"source": "uploaded_frame"}

    if payload.image_base64:
        frame = _decode_base64_image(payload.image_base64)
    else:
        prev_frame, frame, gt = generate_demo_onboard_frame(
            scenario=payload.demo_scenario,
            era=payload.era,
        )
        source_meta = {"source": "synthetic_demo_frame", **gt}

    result = analyze_frame(
        bgr_frame=frame,
        prev_bgr_frame=prev_frame,
        era=payload.era,
        quality_threshold=payload.quality_threshold,
        include_preview_base64=payload.include_preview,
    )
    result["input_meta"] = source_meta
    return result


@router.get("/eval")
def vision_eval() -> dict[str, Any]:
    if VISION_EVAL_PATH.exists():
        try:
            return json.loads(VISION_EVAL_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return run_vision_ablation_benchmark(n_samples=180, seed=42, save_report=True)
