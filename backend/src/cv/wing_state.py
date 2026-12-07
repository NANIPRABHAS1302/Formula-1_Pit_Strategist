from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def classify_wing_state(
    bgr_frame: np.ndarray,
    era: str = "2026",
    abstained: bool = False,
) -> dict[str, Any]:
    """
    Era-conditioned rear-wing ROI crop + horizontal flap-gap slot classifier.

    - 2018-2025: DRS_OPEN / DRS_CLOSED / OCCLUDED/UNKNOWN
    - 2026:      ACTIVE_STRAIGHT / ACTIVE_CORNER / OCCLUDED/UNKNOWN
    """
    is_2026 = "2026" in era
    open_label = "ACTIVE_STRAIGHT" if is_2026 else "DRS_OPEN"
    closed_label = "ACTIVE_CORNER" if is_2026 else "DRS_CLOSED"

    if abstained:
        return {
            "era": era,
            "state": "OCCLUDED/UNKNOWN",
            "confidence": 0.0,
            "slot_gap_ratio": 0.0,
            "roi_box": [0.32, 0.08, 0.68, 0.30],
            "note": "Abstained due to quality-gate failure.",
        }

    h, w = bgr_frame.shape[:2]
    y0, y1 = int(h * 0.08), int(h * 0.30)
    x0, x1 = int(w * 0.32), int(w * 0.68)
    roi = bgr_frame[y0:y1, x0:x1]
    if roi.size == 0:
        return {
            "era": era,
            "state": "OCCLUDED/UNKNOWN",
            "confidence": 0.0,
            "slot_gap_ratio": 0.0,
            "roi_box": [0.32, 0.08, 0.68, 0.30],
        }

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    # Wing flap assembly sits as dark carbon horizontal structure; open slot shows bright horizontal strip across mid-ROI
    row_means = gray.mean(axis=1)
    mid_band = row_means[len(row_means) // 4 : (3 * len(row_means)) // 4]
    dark_wings = float(np.mean(gray < 85))

    if dark_wings < 0.08 or float(gray.std()) < 14.0:
        return {
            "era": era,
            "state": "OCCLUDED/UNKNOWN",
            "confidence": 0.25,
            "slot_gap_ratio": 0.0,
            "roi_box": [0.32, 0.08, 0.68, 0.30],
            "note": "Rear-wing carbon silhouette not clearly visible in ROI.",
        }

    # Bright slot-gap rows between dark upper flap & lower mainplane
    bright_slot_rows = float(np.mean(mid_band > 115.0)) if len(mid_band) else 0.0
    # Horizontal Sobel gradient energy captures crisp dual-edge slot opening
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    horiz_edge_strength = float(np.mean(np.abs(gy))) / 40.0

    open_score = float(np.clip(0.75 * bright_slot_rows + 0.25 * min(1.0, horiz_edge_strength), 0.0, 1.0))
    is_open = bright_slot_rows >= 0.16

    confidence = float(np.clip(0.58 + abs(bright_slot_rows - 0.16) * 2.1, 0.55, 0.96))
    return {
        "era": era,
        "state": open_label if is_open else closed_label,
        "confidence": round(confidence, 3),
        "slot_gap_ratio": round(bright_slot_rows, 4),
        "open_score": round(open_score, 4),
        "roi_box": [0.32, 0.08, 0.68, 0.30],
    }
