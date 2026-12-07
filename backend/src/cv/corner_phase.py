from __future__ import annotations

from typing import Any

import cv2
import numpy as np

CORNER_PHASES: tuple[str, ...] = ("straight", "braking", "turn-in", "apex", "exit")


def _synthesize_prev_frame(bgr_frame: np.ndarray, kappa_hint: float) -> np.ndarray:
    """Create a mild backward-warped reference frame when only a single still frame is uploaded."""
    h, w = bgr_frame.shape[:2]
    # Slight zoom-out + horizontal yaw shift proportional to curvature hint
    scale = 0.965
    tx = (1.0 - scale) * w * 0.5 - kappa_hint * 4.0
    ty = (1.0 - scale) * h * 0.55
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    return cv2.warpAffine(bgr_frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def classify_corner_phase(
    bgr_frame: np.ndarray,
    prev_bgr_frame: np.ndarray | None = None,
    kappa_norm: float | None = 0.0,
    abstained: bool = False,
) -> dict[str, Any]:
    """
    Farneback optical-flow expansion + lateral yaw head predicting corner phase:
    `straight`, `braking`, `turn-in`, `apex`, `exit`.
    """
    if abstained:
        return {
            "phase": "unknown",
            "confidence": 0.0,
            "probabilities": {p: 0.0 for p in CORNER_PHASES},
            "flow_expansion": 0.0,
            "flow_lateral_yaw": 0.0,
            "note": "Abstained due to quality-gate failure.",
        }

    k_val = float(kappa_norm or 0.0)
    prev = prev_bgr_frame if prev_bgr_frame is not None else _synthesize_prev_frame(bgr_frame, k_val)

    g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY) if prev.ndim == 3 else prev
    g2 = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY) if bgr_frame.ndim == 3 else bgr_frame
    if g1.shape != g2.shape:
        g1 = cv2.resize(g1, (g2.shape[1], g2.shape[0]))

    # Downscale for crisp, sub-10ms Farneback optical flow
    small_w, small_h = 160, 90
    s1 = cv2.resize(g1, (small_w, small_h))
    s2 = cv2.resize(g2, (small_w, small_h))

    flow = cv2.calcOpticalFlowFarneback(
        s1, s2, None, pyr_scale=0.5, levels=3, winsize=13, iterations=2, poly_n=5, poly_sigma=1.1, flags=0
    )

    # Lower track region for radial expansion & lateral yaw estimation
    roi_flow = flow[int(small_h * 0.42) :, :, :]
    rh, rw = roi_flow.shape[:2]
    yy, xx = np.mgrid[0:rh, 0:rw]
    cx, cy = rw * 0.5, 0.0
    dx = xx - cx
    dy = yy - cy
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    rx, ry = dx / norm, dy / norm

    # Radial outward flow = forward speed expansion; horizontal mean flow = cornering yaw
    radial = roi_flow[:, :, 0] * rx + roi_flow[:, :, 1] * ry
    flow_expansion = float(np.mean(radial))
    flow_yaw = float(np.mean(roi_flow[:, :, 0]))
    abs_k = abs(k_val)
    abs_yaw = abs(flow_yaw)

    # Lightweight linear-logit phase head combining flow expansion, yaw, and curvature
    logits = np.array(
        [
            # straight: high expansion, low curvature, low yaw
            1.9 + 0.55 * flow_expansion - 3.6 * abs_k - 1.1 * abs_yaw,
            # braking: lower expansion, mild curvature onset
            0.9 - 0.85 * flow_expansion - 0.8 * abs_k + 0.3 * abs_yaw,
            # turn-in: moderate expansion, rising yaw & curvature
            0.5 + 2.2 * abs_k + 1.15 * abs_yaw - 0.25 * flow_expansion,
            # apex: high curvature, low-to-mod expansion, strong yaw
            0.3 + 4.4 * abs_k + 1.5 * abs_yaw - 0.65 * flow_expansion,
            # exit: moderate curvature, rising expansion
            0.6 + 1.9 * abs_k + 0.85 * flow_expansion - 0.4 * abs_yaw,
        ],
        dtype=np.float64,
    )
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    best_idx = int(np.argmax(probs))
    return {
        "phase": CORNER_PHASES[best_idx],
        "confidence": round(float(probs[best_idx]), 4),
        "probabilities": {p: round(float(probs[i]), 4) for i, p in enumerate(CORNER_PHASES)},
        "flow_expansion": round(flow_expansion, 4),
        "flow_lateral_yaw": round(flow_yaw, 4),
    }
