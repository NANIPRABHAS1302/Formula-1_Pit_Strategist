from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.schemas import AeroLapSimRequest
from src.aero.params import CIRCUIT_PROFILES
from src.aero.thermal import run_aero_thermal_simulation

router = APIRouter(prefix="/api/aero", tags=["Aero & Thermal"])


@router.post("/lapsim")
def aero_lapsim(payload: AeroLapSimRequest) -> dict[str, Any]:
    res = run_aero_thermal_simulation(
        circuit=payload.circuit,
        era=payload.era,
        theta_f=payload.theta_f,
        theta_r=payload.theta_r,
        eta_c=payload.eta_c,
        alpha=payload.alpha,
        ambient_temp_c=payload.ambient_temp_c,
    )
    res["available_circuits"] = [
        {"key": p.key, "name": p.name, "length_m": p.length_m, "ambient_temp_c": p.ambient_temp_c}
        for p in CIRCUIT_PROFILES.values()
    ]
    return res
