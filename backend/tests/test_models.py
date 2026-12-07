from __future__ import annotations

from src.data.sample_generator import generate_compact_sample
from src.features.engineering import engineer_features
from src.models.lap_time_model import train_lap_time_models
from src.models.safety_car_model import train_safety_car_model


def test_lap_time_models_metrics_and_shap() -> None:
    df = engineer_features(generate_compact_sample(seed=42))
    bundle = train_lap_time_models(
        df,
        test_season=2025,
        n_group_splits=3,
        lgb_params={"n_estimators": 80},
        xgb_params={"n_estimators": 80},
    )

    ens_mae = bundle.metrics["ensemble"]["mae_sec"]
    ens_rmse = bundle.metrics["ensemble"]["rmse_sec"]
    assert 0.05 < ens_mae < 1.2, f"Unexpected MAE: {ens_mae}"
    assert ens_rmse >= ens_mae
    assert bundle.metrics["ensemble"]["r2"] > 0.5

    assert len(bundle.shap_importance) > 5
    assert all(item["mean_abs_shap"] >= 0.0 for item in bundle.shap_importance)

    pred = bundle.predict_single_lap(
        {"circuit": "bahrain", "compound": "MEDIUM", "lap_number": 20, "tyre_age": 12}
    )
    assert 60.0 < pred["predicted_lap_time_sec"] < 140.0
    assert pred["tyre_deg_rate_sec_per_lap"] >= 0.0

    curve = bundle.predict_degradation_curve("bahrain", "SOFT", max_tyre_age=20)
    assert len(curve) == 20
    assert curve[-1]["cumulative_deg_sec"] >= curve[0]["cumulative_deg_sec"]


def test_safety_car_calibrated_model_brier_score() -> None:
    df = engineer_features(generate_compact_sample(seed=42))
    sc_bundle = train_safety_car_model(df, test_season=2025, calibration_method="sigmoid")

    brier = sc_bundle.metrics["brier_score"]
    assert 0.0 <= brier < 0.25
    assert len(sc_bundle.calibration_bins) >= 2

    out = sc_bundle.predict_proba_lap(
        {"circuit": "monaco", "lap_number": 25, "total_laps": 78, "rainfall": 0.0}
    )
    assert 0.0 < out["lap_sc_vsc_probability"] < 1.0
    assert 0.0 < out["remaining_race_sc_probability"] <= 1.0
