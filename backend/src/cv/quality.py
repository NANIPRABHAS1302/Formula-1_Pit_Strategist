from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class FrameQualityMetrics:
    laplacian_variance: float
    blur_score: float
    fft_streak_score: float
    exposure_over_ratio: float
    exposure_under_ratio: float
    contrast_std: float
    occlusion_spray_score: float
    quality_score: float
    failure_modes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "laplacian_variance": round(self.laplacian_variance, 2),
            "blur_score": round(self.blur_score, 4),
            "fft_streak_score": round(self.fft_streak_score, 4),
            "exposure_over_ratio": round(self.exposure_over_ratio, 4),
            "exposure_under_ratio": round(self.exposure_under_ratio, 4),
            "contrast_std": round(self.contrast_std, 2),
            "occlusion_spray_score": round(self.occlusion_spray_score, 4),
            "quality_score": round(self.quality_score, 4),
            "failure_modes": list(self.failure_modes),
        }


def compute_fft_streak_score(gray: np.ndarray) -> float:
    """
    Directional 2D FFT streak score in [0, 1].
    Motion blur or dense directional rain streaks concentrate high-frequency energy
    along a narrow orthogonal orientation band, creating high angular anisotropy.
    """
    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32) - float(gray.mean())))
    mag = np.log1p(np.abs(f))

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_min = min(h, w) * 0.08
    r_max = min(h, w) * 0.45
    ring = (rr >= r_min) & (rr <= r_max)
    if not np.any(ring):
        return 0.0

    angles = np.arctan2(yy - cy, xx - cx) % np.pi
    bins = np.linspace(0.0, np.pi, 13)
    bin_means = []
    for i in range(12):
        m = ring & (angles >= bins[i]) & (angles < bins[i + 1])
        if np.any(m):
            bin_means.append(float(mag[m].mean()))
    if len(bin_means) < 4:
        return 0.0
    arr = np.array(bin_means, dtype=np.float64)
    anisotropy = float((arr.max() - arr.min()) / max(arr.mean(), 1e-6))
    return float(np.clip((anisotropy - 0.16) / 0.42, 0.0, 1.0))


def assess_frame_quality(bgr_frame: np.ndarray) -> FrameQualityMetrics:
    """Evaluate frame sharpness, directional streaks, exposure/glare, and spray/occlusion."""
    if bgr_frame.ndim == 2:
        gray = bgr_frame
    else:
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

    # 1. Laplacian variance (motion blur / defocus)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Sharpness score saturates around lap_var >= 140
    sharpness_ok = float(np.clip(lap_var / 140.0, 0.0, 1.0))
    blur_score = 1.0 - sharpness_ok

    # 2. Directional FFT streak score
    streak_score = compute_fft_streak_score(gray)

    # 3. Exposure / glare histogram
    over_ratio = float(np.mean(gray >= 242))
    under_ratio = float(np.mean(gray <= 16))
    contrast_std = float(gray.std())
    exposure_penalty = float(
        np.clip(max(0.0, over_ratio - 0.16) * 2.2 + max(0.0, under_ratio - 0.25) * 1.8, 0.0, 1.0)
    )
    if contrast_std < 22.0:
        exposure_penalty = max(exposure_penalty, float((22.0 - contrast_std) / 22.0))

    # 4. Occlusion / rain spray heuristic in lower-center track field-of-view
    h, w = gray.shape
    roi = gray[int(h * 0.35) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    roi_lap = float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else lap_var
    bright_haze = float(np.mean((roi >= 150) & (roi <= 235))) if roi.size else 0.0
    low_edge_ratio = float(np.clip(1.0 - roi_lap / 95.0, 0.0, 1.0))
    occlusion_score = float(np.clip(0.55 * low_edge_ratio + 0.45 * max(0.0, bright_haze - 0.35) * 2.0, 0.0, 1.0))

    # Failure mode flags
    failure_modes: list[str] = []
    if lap_var < 55.0:
        failure_modes.append("MOTION_BLUR")
    if streak_score > 0.62:
        failure_modes.append("DIRECTIONAL_STREAK")
    if over_ratio > 0.26:
        failure_modes.append("OVEREXPOSED_GLARE")
    if under_ratio > 0.42:
        failure_modes.append("UNDEREXPOSED_DARK")
    if contrast_std < 20.0:
        failure_modes.append("LOW_CONTRAST_WASH")
    if occlusion_score > 0.62:
        failure_modes.append("SPRAY_OR_OCCLUSION")

    quality_score = float(
        np.clip(
            1.0 - (0.42 * blur_score + 0.16 * streak_score + 0.22 * exposure_penalty + 0.20 * occlusion_score),
            0.0,
            1.0,
        )
    )

    return FrameQualityMetrics(
        laplacian_variance=lap_var,
        blur_score=blur_score,
        fft_streak_score=streak_score,
        exposure_over_ratio=over_ratio,
        exposure_under_ratio=under_ratio,
        contrast_std=contrast_std,
        occlusion_spray_score=occlusion_score,
        quality_score=quality_score,
        failure_modes=failure_modes,
    )
