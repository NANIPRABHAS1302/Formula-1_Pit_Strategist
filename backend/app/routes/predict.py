from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import (
    LapTimePredictRequest,
    LapTimePredictResponse,
    SafetyCarPredictRequest,
    SafetyCarPredictResponse,
    TyreDegRequest,
    TyreDegResponse,
)
from src.features.engineering import STREET_CIRCUITS
from src.simulation.physics import compute_dirty_air_penalty, get_circuit_spec

router = APIRouter(prefix="/api/predict", tags=["Predict"])


@router.post("/lap-time", response_model=LapTimePredictResponse)
def predict_lap_time(payload: LapTimePredictRequest, request: Request) -> LapTimePredictResponse:
    lap_bundle = request.app.state.lap_time_bundle
    pred = lap_bundle.predict_single_lap(payload.model_dump())
    return LapTimePredictResponse(
        circuit=payload.circuit.lower(),
        compound=payload.compound,
        predicted_delta_sec=pred["predicted_delta_sec"],
        predicted_lap_time_sec=pred["predicted_lap_time_sec"],
        lightgbm_lap_time_sec=pred["lightgbm_lap_time_sec"],
        xgboost_lap_time_sec=pred["xgboost_lap_time_sec"],
        tyre_deg_rate_sec_per_lap=pred["tyre_deg_rate_sec_per_lap"],
        circuit_base_pace_sec=pred["circuit_base_pace_sec"],
        shap_top_features=lap_bundle.shap_importance[:10],
    )


@router.post("/tyre-deg", response_model=TyreDegResponse)
def predict_tyre_degradation(payload: TyreDegRequest, request: Request) -> TyreDegResponse:
    lap_bundle = request.app.state.lap_time_bundle
    spec = get_circuit_spec(payload.circuit)
    curves = {}
    for comp in payload.compounds:
        curves[comp] = lap_bundle.predict_degradation_curve(
            circuit=spec.key,
            compound=comp,
            max_tyre_age=payload.max_tyre_age,
            track_temp=payload.track_temp,
            rainfall=payload.rainfall,
            constructor_pace_offset=payload.constructor_pace_offset,
            gap_ahead=payload.gap_ahead,
            reg_era=payload.reg_era,
        )
    dirty_pen = round(
        compute_dirty_air_penalty(payload.gap_ahead, spec.overtaking_difficulty, reg_era=payload.reg_era),
        4,
    )
    return TyreDegResponse(
        circuit=spec.key,
        is_street=spec.key in STREET_CIRCUITS,
        track_temp=payload.track_temp,
        rainfall=payload.rainfall,
        dirty_air_penalty_sec=dirty_pen,
        curves=curves,
        shap_importance=lap_bundle.shap_importance[:12],
    )


@router.post("/safety-car", response_model=SafetyCarPredictResponse)
def predict_safety_car(payload: SafetyCarPredictRequest, request: Request) -> SafetyCarPredictResponse:
    sc_bundle = request.app.state.safety_car_bundle
    pred = sc_bundle.predict_proba_lap(payload.model_dump())
    return SafetyCarPredictResponse(
        circuit=payload.circuit.lower(),
        is_street=payload.circuit.lower() in STREET_CIRCUITS,
        lap_sc_vsc_probability=pred["lap_sc_vsc_probability"],
        lap_sc_probability=pred["lap_sc_probability"],
        lap_vsc_probability=pred["lap_vsc_probability"],
        remaining_race_sc_probability=pred["remaining_race_sc_probability"],
        brier_score=pred["brier_score"],
        calibration_bins=sc_bundle.calibration_bins,
    )
