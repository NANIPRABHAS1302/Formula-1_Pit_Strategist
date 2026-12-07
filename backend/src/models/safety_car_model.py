from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.engineering import (
    REG_ERA_TO_ID,
    SAFETY_CAR_FEATURE_COLS,
    STREET_CIRCUITS,
    build_safety_car_lap_table,
    get_season_holdout_split,
)


class SafetyCarModelBundle:
    """Calibrated Safety Car / VSC / Red Flag probability classifier."""

    def __init__(
        self,
        model: CalibratedClassifierCV,
        feature_cols: list[str],
        metrics: dict[str, Any],
        calibration_bins: list[dict[str, float]],
        circuit_priors: dict[str, float] | None = None,
        global_prior: float = 0.06,
    ) -> None:
        self.model = model
        self.feature_cols = feature_cols
        self.metrics = metrics
        self.calibration_bins = calibration_bins
        self.circuit_priors = circuit_priors or {}
        self.global_prior = global_prior

    def predict_proba_lap(self, payload: dict[str, Any]) -> dict[str, float]:
        circuit = str(payload.get("circuit", "bahrain")).lower()
        total_laps = max(1, int(payload.get("total_laps", 57)))
        lap_number = int(payload.get("lap_number", 20))
        rainfall = float(payload.get("rainfall", 0.0))
        track_temp = float(payload.get("track_temp", 32.0))
        humidity = float(payload.get("humidity", 50.0))
        close_pack_ratio = float(payload.get("close_pack_ratio", 0.35))
        mean_tyre_age = float(payload.get("mean_tyre_age", 14.0))
        pit_window_active = float(payload.get("pit_window_active", 0.15))
        reg_era = str(payload.get("reg_era", "2022-2025"))

        row = {
            "lap_progress": float(np.clip(lap_number / total_laps, 0.0, 1.0)),
            "lap_number": lap_number,
            "street_circuit": int(circuit in STREET_CIRCUITS),
            "rainfall": rainfall,
            "track_temp": track_temp,
            "humidity": humidity,
            "close_pack_ratio": close_pack_ratio,
            "mean_tyre_age": mean_tyre_age,
            "pit_window_active": pit_window_active,
            "reg_era_id": REG_ERA_TO_ID.get(reg_era, 1),
            "is_2026_era": int(reg_era == "2026"),
            "circuit_sc_prior": float(self.circuit_priors.get(circuit, self.global_prior)),
        }
        X_df = pd.DataFrame([row])[self.feature_cols]
        lap_prob = float(np.clip(self.model.predict_proba(X_df)[0, 1], 0.002, 0.95))
        remaining_laps = max(1, total_laps - lap_number)
        race_remaining_prob = float(1.0 - (1.0 - lap_prob) ** min(remaining_laps, 25))
        vsc_share = 0.34
        return {
            "lap_sc_vsc_probability": round(lap_prob, 4),
            "lap_sc_probability": round(lap_prob * (1.0 - vsc_share), 4),
            "lap_vsc_probability": round(lap_prob * vsc_share, 4),
            "remaining_race_sc_probability": round(race_remaining_prob, 4),
            "brier_score": float(self.metrics.get("brier_score", 0.0)),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> SafetyCarModelBundle:
        return joblib.load(path)


def train_safety_car_model(
    engineered_df: pd.DataFrame,
    test_season: int = 2026,
    calibration_method: str = "sigmoid",
) -> SafetyCarModelBundle:
    """Train calibrated Safety Car / VSC / Red Flag classifier with strict season holdout."""
    sc_df = build_safety_car_lap_table(engineered_df)
    train_df, test_df = get_season_holdout_split(sc_df, test_season=test_season)

    actual_test_season = int(test_df["season"].max())
    train_seasons = sorted(int(s) for s in train_df["season"].unique())

    X_train = train_df[SAFETY_CAR_FEATURE_COLS]
    y_train = train_df["target_sc_event"].values
    X_test = test_df[SAFETY_CAR_FEATURE_COLS]
    y_test = test_df["target_sc_event"].values

    base = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.4, max_iter=600, random_state=42)),
        ]
    )
    method = "sigmoid" if calibration_method not in {"sigmoid", "isotonic"} else calibration_method
    calibrated = CalibratedClassifierCV(estimator=base, method=method, cv=5)
    calibrated.fit(X_train, y_train)

    probs = np.clip(calibrated.predict_proba(X_test)[:, 1], 1e-5, 1.0 - 1e-5)
    brier = float(brier_score_loss(y_test, probs))
    ll = float(log_loss(y_test, probs, labels=[0, 1]))
    auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 0.5
    base_rate = float(np.mean(y_test))
    baseline_brier = float(brier_score_loss(y_test, np.full_like(probs, np.mean(y_train))))

    prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=5, strategy="quantile")
    cal_bins = [
        {"mean_predicted": round(float(p), 4), "fraction_positive": round(float(t), 4)}
        for t, p in zip(prob_true, prob_pred)
    ]

    # Store training-only circuit SC priors for zero-leakage inference
    circuit_priors = train_df.groupby("circuit")["target_sc_event"].mean().to_dict()
    alias_map = {
        "albert_park": "melbourne",
        "americas": "austin",
        "catalunya": "barcelona",
        "marina_bay": "singapore",
        "vegas": "las_vegas",
        "yas_marina": "abu_dhabi",
    }
    priors = {str(k): float(v) for k, v in circuit_priors.items()}
    for cref, short in alias_map.items():
        if cref in priors and short not in priors:
            priors[short] = priors[cref]

    metrics = {
        "calibration_method": method,
        "train_seasons": train_seasons,
        "test_season": actual_test_season,
        "brier_score": round(brier, 5),
        "baseline_brier_score": round(baseline_brier, 5),
        "brier_skill_score": round(float(1.0 - brier / max(baseline_brier, 1e-6)), 4),
        "log_loss": round(ll, 5),
        "roc_auc": round(auc, 4),
        "test_positive_rate": round(base_rate, 4),
        "train_race_laps": int(len(train_df)),
        "test_race_laps": int(len(test_df)),
        "includes_sc_vsc_red_flag": True,
    }

    return SafetyCarModelBundle(
        model=calibrated,
        feature_cols=SAFETY_CAR_FEATURE_COLS,
        metrics=metrics,
        calibration_bins=cal_bins,
        circuit_priors=priors,
        global_prior=float(np.mean(y_train)),
    )
