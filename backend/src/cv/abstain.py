from __future__ import annotations

from typing import Any

import numpy as np

from src.cv.quality import FrameQualityMetrics

UNOBSERVABLE_QUANTITIES: list[dict[str, str]] = [
    {
        "quantity": "Internal Engine / ICE Oil & Coolant Temperature",
        "reason": "Sealed inside carbon bodywork; visible-spectrum RGB onboard cameras cannot sense internal thermal states.",
    },
    {
        "quantity": "MGU-K, Energy Store (Battery) & Inverter Core Temperature",
        "reason": "Requires direct CAN-bus thermistor telemetry; no optical signature in RGB frames.",
    },
    {
        "quantity": "Brake Disc Core & Caliper Fluid Temperature",
        "reason": "Visible glow occurs only near extreme thermal saturation; accurate core temperatures require IR pyrometers/telemetry.",
    },
    {
        "quantity": "Metric Track Width / Absolute Curvature Radius (meters)",
        "reason": "Uncalibrated broadcast/onboard frames lack intrinsic focal-length & camera-extrinsic calibration (scale_unknown=true).",
    },
    {
        "quantity": "Tyre Bulk / Carcass Internal Temperature & Remaining Tread (mm)",
        "reason": "RGB imagery sees surface marbling/graining only, not subsurface carcass temperature or wear depth.",
    },
]


def decide_abstention(
    quality: FrameQualityMetrics,
    quality_threshold: float = 0.52,
) -> tuple[bool, str | None]:
    """Selective prediction quality gate: abstain when frame quality fails safe operating envelope."""
    severe = {"MOTION_BLUR", "OVEREXPOSED_GLARE", "UNDEREXPOSED_DARK", "SPRAY_OR_OCCLUSION"}
    triggered_severe = [f for f in quality.failure_modes if f in severe]

    if quality.quality_score < quality_threshold:
        reason = (
            f"Quality score {quality.quality_score:.2f} below threshold {quality_threshold:.2f}"
            + (f" ({', '.join(quality.failure_modes)})" if quality.failure_modes else "")
        )
        return True, reason

    if len(triggered_severe) >= 2:
        return True, f"Multiple severe degradations detected ({', '.join(triggered_severe)})"

    return False, None


def compute_risk_coverage_curve(
    quality_scores: np.ndarray,
    is_correct: np.ndarray,
    n_points: int = 10,
) -> list[dict[str, float]]:
    """
    Compute selective prediction Risk-Coverage curve:
    sorting frames by descending quality_score, measure error rate (risk) at each coverage fraction.
    """
    order = np.argsort(-quality_scores)
    q_sorted = quality_scores[order]
    c_sorted = is_correct[order].astype(np.float64)
    n = len(c_sorted)
    if n == 0:
        return []

    coverages = np.linspace(0.20, 1.0, n_points)
    curve: list[dict[str, float]] = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        acc = float(c_sorted[:k].mean())
        risk = 1.0 - acc
        thr = float(q_sorted[k - 1])
        curve.append(
            {
                "coverage": round(k / n, 3),
                "selective_risk": round(risk, 4),
                "selective_accuracy": round(acc, 4),
                "quality_threshold": round(thr, 3),
            }
        )
    return curve
