from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def estimate_normalized_curvature(
    bgr_frame: np.ndarray,
    abstained: bool = False,
    n_mc: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Classical HSV/Canny + Hough track-edge spline fitter with Monte Carlo FOV & camera-height
    homography sampling. Always returns normalized curvature with explicit `scale_unknown: True`
    (never claims metric meters from uncalibrated frames).
    """
    if abstained:
        return {
            "scale_unknown": True,
            "units": "normalized_image_curvature_no_metric_calibration",
            "kappa_norm_mean": None,
            "kappa_norm_std": None,
            "ci95_low": None,
            "ci95_high": None,
            "turn_direction": "UNKNOWN",
            "edges_detected": 0,
            "note": "Abstained due to quality-gate failure.",
        }

    h, w = bgr_frame.shape[:2]
    roi = bgr_frame[int(h * 0.45) : int(h * 0.95), :]
    rh, rw = roi.shape[:2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Detect white/red kerb markings and high-contrast track boundaries
    white_mask = cv2.inRange(hsv, np.array([0, 0, 170]), np.array([180, 65, 255]))
    red_mask1 = cv2.inRange(hsv, np.array([0, 90, 90]), np.array([12, 255, 255]))
    red_mask2 = cv2.inRange(hsv, np.array([165, 90, 90]), np.array([180, 255, 255]))
    kerb_mask = cv2.bitwise_or(white_mask, cv2.bitwise_or(red_mask1, red_mask2))

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 145)
    combined_edges = cv2.bitwise_or(edges, cv2.Canny(kerb_mask, 50, 150))

    lines = cv2.HoughLinesP(
        combined_edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=22,
        minLineLength=max(12, rw // 16),
        maxLineGap=14,
    )

    # Extract track centerline x(y) across horizontal scanlines from kerb/edge detections
    scan_ys = np.linspace(int(rh * 0.12), int(rh * 0.90), 12, dtype=int)
    xs_center: list[float] = []
    ys_center: list[float] = []
    for sy in scan_ys:
        row_band = combined_edges[max(0, sy - 2) : min(rh, sy + 3), :]
        cols = np.where(row_band > 0)[1]
        if len(cols) >= 2:
            # Left & right track edge quantiles
            left_x = float(np.percentile(cols, 12))
            right_x = float(np.percentile(cols, 88))
            if right_x - left_x >= rw * 0.14:
                xs_center.append(0.5 * (left_x + right_x) / rw)
                ys_center.append(sy / rh)

    n_lines = 0 if lines is None else int(len(lines))
    if len(xs_center) < 4:
        return {
            "scale_unknown": True,
            "units": "normalized_image_curvature_no_metric_calibration",
            "kappa_norm_mean": 0.0,
            "kappa_norm_std": 0.18,
            "ci95_low": -0.35,
            "ci95_high": 0.35,
            "turn_direction": "STRAIGHT",
            "edges_detected": n_lines,
            "note": "Sparse track edges; high uncertainty band reported.",
        }

    x_arr = np.array(xs_center, dtype=np.float64)
    y_arr = np.array(ys_center, dtype=np.float64)

    # Monte Carlo sampling over unknown camera FOV (58-82 deg) & T-cam pitch/height perspective warp
    rng = np.random.default_rng(seed)
    kappas = np.empty(n_mc, dtype=np.float64)
    for i in range(n_mc):
        fov_scale = rng.uniform(0.78, 1.24)
        pitch_warp = rng.uniform(0.65, 1.35)
        # Approximate bird's-eye longitudinal coordinate under uncertain homography
        z_bev = 1.0 / np.maximum(0.18, y_arr * pitch_warp + 0.15)
        z_norm = (z_bev - z_bev.min()) / max(1e-6, z_bev.max() - z_bev.min())
        x_bev = (x_arr - 0.5) * (1.0 + 0.65 * z_norm) * fov_scale
        coeffs = np.polyfit(z_norm, x_bev, deg=2)
        # Normalized signed second derivative 2*a clamped to [-1, 1]
        kappas[i] = float(np.clip(2.0 * coeffs[0], -1.0, 1.0))

    k_mean = float(kappas.mean())
    k_std = float(max(0.025, kappas.std()))
    ci_lo = float(np.clip(np.percentile(kappas, 2.5), -1.0, 1.0))
    ci_hi = float(np.clip(np.percentile(kappas, 97.5), -1.0, 1.0))

    if abs(k_mean) < 0.10:
        direction = "STRAIGHT"
    elif k_mean > 0:
        direction = "RIGHT"
    else:
        direction = "LEFT"

    return {
        "scale_unknown": True,
        "units": "normalized_image_curvature_no_metric_calibration",
        "kappa_norm_mean": round(k_mean, 4),
        "kappa_norm_std": round(k_std, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "turn_direction": direction,
        "edges_detected": n_lines,
    }
