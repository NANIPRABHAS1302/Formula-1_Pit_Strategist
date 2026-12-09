from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import aero, constructors, drivers, optimization, predict, simulate, vision
from app.schemas import HealthResponse
from src.data.build_dataset import ROOT_DIR
from src.data.sample_generator import generate_compact_sample
from src.features.engineering import engineer_features
from src.models.lap_time_model import LapTimeModelBundle, train_lap_time_models
from src.models.safety_car_model import SafetyCarModelBundle, train_safety_car_model
from src.rl.inference import PitStrategistInference
from src.simulation.physics import get_all_circuit_specs

logger = logging.getLogger(__name__)


def _load_config() -> dict[str, Any]:
    with (ROOT_DIR / "config" / "config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_or_bootstrap_models(cfg: dict[str, Any]) -> tuple[LapTimeModelBundle, SafetyCarModelBundle, PitStrategistInference]:
    models_dir = ROOT_DIR / cfg["models"]["artifacts_dir"]
    lap_path = models_dir / "lap_time_bundle.joblib"
    sc_path = models_dir / "safety_car_bundle.joblib"
    ppo_path = ROOT_DIR / cfg["rl"]["model_path"]

    if lap_path.exists() and sc_path.exists():
        lap_bundle = LapTimeModelBundle.load(lap_path)
        sc_bundle = SafetyCarModelBundle.load(sc_path)
    else:
        logger.warning("Pre-trained model artifacts missing; bootstrapping fast models from sample fixture...")
        sample_path = ROOT_DIR / cfg["data"]["sample_dataset"]
        if sample_path.exists():
            df = pd.read_parquet(sample_path)
        else:
            df = engineer_features(generate_compact_sample(seed=42))
        lap_bundle = train_lap_time_models(
            df,
            test_season=2025,
            n_group_splits=3,
            lgb_params={"n_estimators": 80},
            xgb_params={"n_estimators": 80},
        )
        sc_bundle = train_safety_car_model(df, test_season=2025, calibration_method="sigmoid")

    rl_engine = PitStrategistInference(model_path=ppo_path if ppo_path.exists() else None)
    return lap_bundle, sc_bundle, rl_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = _load_config()
    lap_bundle, sc_bundle, rl_engine = _load_or_bootstrap_models(cfg)
    app.state.config = cfg
    app.state.lap_time_bundle = lap_bundle
    app.state.safety_car_bundle = sc_bundle
    app.state.rl_engine = rl_engine
    yield


app = FastAPI(
    title="Formula-1 Pit Strategist API",
    description="End-to-end F1 Tyre Degradation, Calibrated Safety Car Prediction, MaskablePPO Pit Strategy Optimization, and Constructors' Championship Monte Carlo API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict.router)
app.include_router(simulate.router)
app.include_router(constructors.router)
app.include_router(drivers.router)
app.include_router(aero.router)
app.include_router(optimization.router)
app.include_router(vision.router)


def _read_metrics_report() -> dict[str, Any]:
    path = ROOT_DIR / "reports" / "metrics.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    metrics = _read_metrics_report()
    rl_engine: PitStrategistInference = app.state.rl_engine
    return HealthResponse(
        status="ok",
        models_loaded={
            "lap_time_ensemble": app.state.lap_time_bundle is not None,
            "safety_car_calibrated": app.state.safety_car_bundle is not None,
            "maskable_ppo_rl": rl_engine.policy_loaded,
        },
        circuits_count=len(get_all_circuit_specs()),
        metrics_available=bool(metrics),
        metrics_summary={
            "lap_time_ensemble_mae_sec": metrics.get("lap_time_model", {}).get("ensemble", {}).get("mae_sec"),
            "safety_car_brier_score": metrics.get("safety_car_model", {}).get("brier_score"),
            "rl_gain_vs_1stop_sec": metrics.get("rl_benchmark", {}).get("ppo_gain_vs_1stop_sec"),
        },
    )


@app.get("/api/metrics", tags=["System"])
def get_metrics() -> dict[str, Any]:
    metrics = _read_metrics_report()
    circuits = [asdict(spec) for spec in get_all_circuit_specs()]
    return {
        "metrics": metrics,
        "circuits": circuits,
        "shap_importance": app.state.lap_time_bundle.shap_importance[:12],
    }
