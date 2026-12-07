from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from src.aero.params import get_era_params
from src.aero.polar import evaluate_polar
from src.aero.qss_lapsim import run_qss_lapsim
from src.aero.thermal import integrate_pu_thermal_ode, run_aero_thermal_simulation


def test_drag_is_strictly_monotonic_with_cooling_opening() -> None:
    era_26 = get_era_params("2026")
    era_25 = get_era_params("2018-2025")
    cool_grid = [0.0, 0.25, 0.5, 0.75, 1.0]

    for ep in (era_25, era_26):
        cds = [
            evaluate_polar(0.5, 0.5, eta_c=ec, alpha=0.7, era_params=ep, in_drs_zone=False).cd
            for ec in cool_grid
        ]
        for a, b in zip(cds, cds[1:]):
            assert b > a, f"Expected strictly monotonic C_D with cooling opening: {cds}"


def test_thermal_constraint_triggers_on_tight_cooling_and_clears_on_open_cooling() -> None:
    qss_tight = run_qss_lapsim(circuit="singapore", era="2026", theta_f=0.5, theta_r=0.5, eta_c=0.04, alpha=0.8)
    therm_tight = integrate_pu_thermal_ode(qss_tight, eta_c=0.04)

    qss_open = run_qss_lapsim(circuit="singapore", era="2026", theta_f=0.5, theta_r=0.5, eta_c=0.75, alpha=0.8)
    therm_open = integrate_pu_thermal_ode(qss_open, eta_c=0.75)

    assert therm_tight.constraint_violated is True
    assert therm_tight.violation_c > 0.0
    assert therm_open.constraint_violated is False
    assert therm_open.peak_temp_c < therm_tight.peak_temp_c
    # Tight cooling reduces drag => faster QSS lap time (classic aero-thermal tradeoff)
    assert qss_tight.lap_time_sec < qss_open.lap_time_sec


def test_aero_lapsim_api_endpoint() -> None:
    res = run_aero_thermal_simulation(circuit="monza", era="2026", theta_f=0.35, theta_r=0.30, eta_c=0.55, alpha=0.9)
    assert res["summary"]["speed_trap_kmh"] > 300.0
    assert len(res["trace"]) > 40

    with TestClient(app) as client:
        r = client.post(
            "/api/aero/lapsim",
            json={"circuit": "bahrain", "era": "2026", "theta_f": 0.5, "theta_r": 0.5, "eta_c": 0.55, "alpha": 0.8},
        )
        assert r.status_code == 200
        body = r.json()
        assert "summary" in body and "trace" in body and "corners" in body
        assert "surrogate" in body["model_framing"].lower()
