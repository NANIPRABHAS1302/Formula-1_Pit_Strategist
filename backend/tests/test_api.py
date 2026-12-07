from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health_and_metrics_endpoints(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"]["lap_time_ensemble"] is True
    assert body["models_loaded"]["safety_car_calibrated"] is True

    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert len(m.json()["circuits"]) >= 12


def test_predict_endpoints(client: TestClient) -> None:
    r_lap = client.post(
        "/api/predict/lap-time",
        json={"circuit": "bahrain", "compound": "MEDIUM", "lap_number": 20, "tyre_age": 12},
    )
    assert r_lap.status_code == 200
    d_lap = r_lap.json()
    assert d_lap["predicted_lap_time_sec"] > 60.0
    assert len(d_lap["shap_top_features"]) > 0

    r_deg = client.post(
        "/api/predict/tyre-deg",
        json={"circuit": "silverstone", "compounds": ["SOFT", "MEDIUM", "HARD"], "max_tyre_age": 25},
    )
    assert r_deg.status_code == 200
    d_deg = r_deg.json()
    assert set(d_deg["curves"].keys()) == {"SOFT", "MEDIUM", "HARD"}
    assert len(d_deg["curves"]["SOFT"]) == 25

    r_sc = client.post(
        "/api/predict/safety-car",
        json={"circuit": "monaco", "lap_number": 28, "total_laps": 78, "rainfall": 0.0},
    )
    assert r_sc.status_code == 200
    d_sc = r_sc.json()
    assert 0.0 <= d_sc["lap_sc_vsc_probability"] <= 1.0


def test_simulate_endpoints(client: TestClient) -> None:
    r_strat = client.post(
        "/api/simulate/strategy",
        json={"circuit": "bahrain", "start_compound": "MEDIUM", "grid_position": 5, "rainfall_mode": "dry"},
    )
    assert r_strat.status_code == 200
    d_strat = r_strat.json()
    assert len(d_strat["strategies"]) == 4

    r_wi = client.post(
        "/api/simulate/what-if",
        json={"circuit": "singapore", "sc_lap": 25, "start_compound": "MEDIUM"},
    )
    assert r_wi.status_code == 200
    assert r_wi.json()["recommended_call"] in {"BOX_UNDER_SC", "STAY_OUT"}

    r_next = client.post(
        "/api/simulate/next-race",
        json={"circuit": "silverstone", "grid_position": 6, "reg_era": "2026", "n_seeds": 25},
    )
    assert r_next.status_code == 200
    assert len(r_next.json()["top_strategies"]) == 3


def test_constructors_endpoints(client: TestClient) -> None:
    r_st = client.get("/api/constructors/standings?season=2025")
    assert r_st.status_code == 200
    assert len(r_st.json()["standings"]) == 10

    r_proj = client.post(
        "/api/constructors/projection",
        json={"n_sims": 150, "remaining_races": 8, "reg_era": "2022-2025"},
    )
    assert r_proj.status_code == 200
    assert len(r_proj.json()["constructors"]) == 10

    r_dev = client.get("/api/constructors/development?reg_era=2026")
    assert r_dev.status_code == 200
    assert len(r_dev.json()["teams"]) == 10
