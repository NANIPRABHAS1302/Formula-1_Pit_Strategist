from __future__ import annotations

import cv2
from fastapi.testclient import TestClient

from app.main import app
from src.cv.fusion import analyze_frame, generate_demo_onboard_frame


def test_quality_gate_abstains_on_blurred_spray_and_accepts_clean_frame() -> None:
    prev_clean, curr_clean, _ = generate_demo_onboard_frame("clean_drs_straight", era="2026", seed=10)
    res_clean = analyze_frame(curr_clean, prev_bgr_frame=prev_clean, era="2026")
    assert res_clean["abstain"] is False
    assert res_clean["quality"]["quality_score"] >= 0.52
    assert res_clean["line_curvature"]["scale_unknown"] is True
    assert res_clean["wing_state"]["state"] == "ACTIVE_STRAIGHT"

    # Heavily blurred / wet-spray frame MUST trigger quality gate abstention
    prev_blur, curr_blur, _ = generate_demo_onboard_frame("blurred_wet_spray", era="2026", seed=10)
    heavy_blur = cv2.GaussianBlur(curr_blur, (21, 21), 0)
    res_blur = analyze_frame(heavy_blur, prev_bgr_frame=prev_blur, era="2026")
    assert res_blur["abstain"] is True
    assert "MOTION_BLUR" in res_blur["failure_modes"]
    assert res_blur["wing_state"]["state"] == "OCCLUDED/UNKNOWN"
    assert res_blur["line_curvature"]["scale_unknown"] is True


def test_era_conditioned_wing_state_labels() -> None:
    _, curr_25, _ = generate_demo_onboard_frame("clean_drs_straight", era="2018-2025", seed=20)
    res_25 = analyze_frame(curr_25, era="2018-2025")
    assert res_25["wing_state"]["state"] in {"DRS_OPEN", "DRS_CLOSED"}

    _, curr_26, _ = generate_demo_onboard_frame("apex_corner", era="2026", seed=20)
    res_26 = analyze_frame(curr_26, era="2026")
    assert res_26["wing_state"]["state"] in {"ACTIVE_STRAIGHT", "ACTIVE_CORNER"}


def test_vision_api_response_schema_and_unobservables() -> None:
    with TestClient(app) as client:
        r_an = client.post(
            "/api/vision/analyze",
            json={"demo_scenario": "apex_corner", "era": "2026", "include_preview": True},
        )
        assert r_an.status_code == 200
        body = r_an.json()
        for key in ("quality", "abstain", "uncertainty", "failure_modes", "unobservables"):
            assert key in body, f"Missing required CV key: {key}"
        assert body["uncertainty"]["scale_unknown"] is True
        assert len(body["unobservables"]) >= 4

        r_ev = client.get("/api/vision/eval")
        assert r_ev.status_code == 200
        ev = r_ev.json()
        assert len(ev["risk_coverage_curve"]) >= 5
        assert len(ev["ablation_table"]) == 3
