from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data.sample_generator import COMPOUND_PHYSICS
from src.features.engineering import (
    COMPOUND_CLIFF_REF,
    COMPOUND_TO_ID,
    LAP_TIME_FEATURE_COLS,
    REG_ERA_TO_ID,
    STREET_CIRCUITS,
    get_group_kfold_splits,
    get_season_holdout_split,
)


class LapTimeModelBundle:
    """Ensemble & benchmark wrapper for LightGBM + XGBoost lap-time & tyre degradation models."""

    def __init__(
        self,
        lgb_model: lgb.LGBMRegressor,
        xgb_model: xgb.XGBRegressor,
        feature_cols: list[str],
        metrics: dict[str, Any],
        shap_importance: list[dict[str, Any]],
        circuit_base_pace: dict[str, float],
        has_native_compounds: bool = True,
        best_model_name: str = "ensemble",
    ) -> None:
        self.lgb_model = lgb_model
        self.xgb_model = xgb_model
        self.feature_cols = feature_cols
        self.metrics = metrics
        self.shap_importance = shap_importance
        self.circuit_base_pace = circuit_base_pace
        self.has_native_compounds = has_native_compounds
        self.best_model_name = best_model_name

    def _compound_physics_adjustment(self, compound: str, tyre_age: int, rainfall: float) -> float:
        """Apply physical Pirelli compound offset when training data lacked native compound labels."""
        if self.has_native_compounds:
            return 0.0
        comp = compound.upper()
        cphys = COMPOUND_PHYSICS.get(comp, COMPOUND_PHYSICS["MEDIUM"])
        med = COMPOUND_PHYSICS["MEDIUM"]
        age = float(max(1, tyre_age))
        cliff_c = max(0.0, age - cphys["cliff_lap"])
        cliff_m = max(0.0, age - med["cliff_lap"])
        deg_diff = (
            (cphys["deg_linear"] - med["deg_linear"]) * age
            + (cphys["deg_quad"] - med["deg_quad"]) * (age**2)
            + 0.14 * (cliff_c**1.35 - cliff_m**1.35)
        )
        rain_diff = 0.0
        if rainfall > 0.2 and comp in {"SOFT", "MEDIUM", "HARD"}:
            rain_diff = 8.5 * rainfall
        elif rainfall <= 0.2 and comp == "INTERMEDIATE":
            rain_diff = 4.2
        return float((cphys["pace_delta"] - med["pace_delta"]) + deg_diff + rain_diff)

    def predict_delta(self, X: pd.DataFrame, model_choice: str | None = None) -> np.ndarray:
        choice = model_choice or self.best_model_name
        Xf = X[self.feature_cols]
        if choice == "lightgbm":
            return self.lgb_model.predict(Xf)
        if choice == "xgboost":
            return self.xgb_model.predict(Xf)
        return 0.5 * self.lgb_model.predict(Xf) + 0.5 * self.xgb_model.predict(Xf)

    def predict_single_lap(self, payload: dict[str, Any]) -> dict[str, float]:
        circuit = str(payload.get("circuit", "bahrain")).lower()
        compound = str(payload.get("compound", "MEDIUM")).upper()
        total_laps = max(1, int(payload.get("total_laps", 57)))
        lap_number = int(payload.get("lap_number", 15))
        tyre_age = max(1, int(payload.get("tyre_age", 10)))
        gap_ahead = float(payload.get("gap_ahead", 2.5))
        track_temp = float(payload.get("track_temp", 32.0))
        air_temp = float(payload.get("air_temp", 24.0))
        humidity = float(payload.get("humidity", 50.0))
        rainfall = float(payload.get("rainfall", 0.0))
        reg_era = str(payload.get("reg_era", "2022-2025"))
        base_pace = float(
            payload.get("circuit_base_pace", self.circuit_base_pace.get(circuit, 90.0))
        )

        comp_id = COMPOUND_TO_ID.get(compound, 1) if self.has_native_compounds else COMPOUND_TO_ID["UNKNOWN"]
        row = {
            "lap_number": lap_number,
            "fuel_proxy": float(np.clip((total_laps - lap_number) / total_laps, 0.0, 1.0)),
            "tyre_age": tyre_age,
            "tyre_age_sq": tyre_age**2,
            "tyre_age_delta": tyre_age - COMPOUND_CLIFF_REF.get(compound, 26.0),
            "compound_id": comp_id,
            "stint_number": int(payload.get("stint_number", 1)),
            "gap_ahead": gap_ahead,
            "in_dirty_air": int(gap_ahead < 1.2),
            "street_circuit": int(circuit in STREET_CIRCUITS),
            "track_temp": track_temp,
            "air_temp": air_temp,
            "humidity": humidity,
            "rainfall": rainfall,
            "track_temp_delta": track_temp - air_temp,
            "constructor_pace_offset": float(payload.get("constructor_pace_offset", 0.0)),
            "rolling_3race_upgrade_delta": float(payload.get("rolling_3race_upgrade_delta", 0.0)),
            "quali_pace_delta": float(payload.get("quali_pace_delta", 0.8)),
            "reg_era_id": REG_ERA_TO_ID.get(reg_era, 1),
            "is_2026_era": int(reg_era == "2026"),
            "circuit_base_pace": base_pace,
        }
        X_df = pd.DataFrame([row])
        adj = self._compound_physics_adjustment(compound, tyre_age, rainfall)
        pred_lgb = float(self.lgb_model.predict(X_df[self.feature_cols])[0]) + adj
        pred_xgb = float(self.xgb_model.predict(X_df[self.feature_cols])[0]) + adj
        pred_ens = 0.5 * (pred_lgb + pred_xgb)

        row_next = dict(row)
        row_next["tyre_age"] = tyre_age + 1
        row_next["tyre_age_sq"] = (tyre_age + 1) ** 2
        row_next["tyre_age_delta"] = (tyre_age + 1) - COMPOUND_CLIFF_REF.get(compound, 26.0)
        adj_next = self._compound_physics_adjustment(compound, tyre_age + 1, rainfall)
        pred_next = float(self.predict_delta(pd.DataFrame([row_next]))[0]) + adj_next
        deg_slope = max(0.0, pred_next - pred_ens)

        return {
            "predicted_delta_sec": round(pred_ens, 4),
            "predicted_lap_time_sec": round(base_pace + pred_ens, 4),
            "lightgbm_lap_time_sec": round(base_pace + pred_lgb, 4),
            "xgboost_lap_time_sec": round(base_pace + pred_xgb, 4),
            "tyre_deg_rate_sec_per_lap": round(deg_slope, 4),
            "circuit_base_pace_sec": round(base_pace, 3),
        }

    def predict_degradation_curve(
        self,
        circuit: str,
        compound: str,
        max_tyre_age: int = 35,
        track_temp: float = 32.0,
        rainfall: float = 0.0,
        constructor_pace_offset: float = 0.0,
        gap_ahead: float = 3.0,
        reg_era: str = "2022-2025",
    ) -> list[dict[str, float]]:
        circuit_key = circuit.lower()
        comp = compound.upper()
        base_pace = self.circuit_base_pace.get(circuit_key, 90.0)
        comp_id = COMPOUND_TO_ID.get(comp, 1) if self.has_native_compounds else COMPOUND_TO_ID["UNKNOWN"]
        rows = []
        adjs = []
        for age in range(1, max_tyre_age + 1):
            rows.append(
                {
                    "lap_number": min(55, age + 5),
                    "fuel_proxy": float(np.clip((58 - (age + 5)) / 58.0, 0.0, 1.0)),
                    "tyre_age": age,
                    "tyre_age_sq": age**2,
                    "tyre_age_delta": age - COMPOUND_CLIFF_REF.get(comp, 26.0),
                    "compound_id": comp_id,
                    "stint_number": 1,
                    "gap_ahead": gap_ahead,
                    "in_dirty_air": int(gap_ahead < 1.2),
                    "street_circuit": int(circuit_key in STREET_CIRCUITS),
                    "track_temp": track_temp,
                    "air_temp": max(10.0, track_temp - 8.0),
                    "humidity": 50.0,
                    "rainfall": rainfall,
                    "track_temp_delta": 8.0,
                    "constructor_pace_offset": constructor_pace_offset,
                    "rolling_3race_upgrade_delta": 0.0,
                    "quali_pace_delta": 0.65,
                    "reg_era_id": REG_ERA_TO_ID.get(reg_era, 1),
                    "is_2026_era": int(reg_era == "2026"),
                    "circuit_base_pace": base_pace,
                }
            )
            adjs.append(self._compound_physics_adjustment(comp, age, rainfall))
        X_df = pd.DataFrame(rows)
        preds = self.predict_delta(X_df) + np.array(adjs)
        baseline_age1 = float(preds[0])
        curve = []
        for idx, age in enumerate(range(1, max_tyre_age + 1)):
            lap_sec = float(base_pace + preds[idx])
            cum_deg = float(preds[idx] - baseline_age1)
            step_deg = float(preds[idx] - preds[idx - 1]) if idx > 0 else 0.0
            curve.append(
                {
                    "tyre_age": age,
                    "predicted_lap_time_sec": round(lap_sec, 4),
                    "cumulative_deg_sec": round(max(0.0, cum_deg), 4),
                    "marginal_deg_sec": round(max(0.0, step_deg), 4),
                }
            )
        return curve

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> LapTimeModelBundle:
        return joblib.load(path)


def train_lap_time_models(
    df: pd.DataFrame,
    test_season: int = 2026,
    n_group_splits: int = 5,
    lgb_params: dict[str, Any] | None = None,
    xgb_params: dict[str, Any] | None = None,
) -> LapTimeModelBundle:
    """Train LightGBM & XGBoost on clean laps with strict chronological season holdout."""
    clean_df = df[df["is_clean_lap"]].copy().reset_index(drop=True)
    train_df, test_df = get_season_holdout_split(clean_df, test_season=test_season)

    actual_test_season = int(test_df["season"].max())
    train_seasons = sorted(int(s) for s in train_df["season"].unique())

    X_train = train_df[LAP_TIME_FEATURE_COLS]
    y_train = train_df["LapTimeDelta"].values
    X_test = test_df[LAP_TIME_FEATURE_COLS]
    y_test = test_df["LapTimeDelta"].values

    lgb_cfg = {
        "n_estimators": 350,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": -1,
    }
    if lgb_params:
        lgb_cfg.update(lgb_params)

    xgb_cfg = {
        "n_estimators": 350,
        "learning_rate": 0.04,
        "max_depth": 6,
        "min_child_weight": 15,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
    }
    if xgb_params:
        xgb_cfg.update(xgb_params)

    cv_maes_lgb: list[float] = []
    cv_maes_xgb: list[float] = []
    for tr_idx, va_idx in get_group_kfold_splits(train_df, n_splits=n_group_splits):
        m_lgb = lgb.LGBMRegressor(**lgb_cfg)
        m_lgb.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        cv_maes_lgb.append(float(mean_absolute_error(y_train[va_idx], m_lgb.predict(X_train.iloc[va_idx]))))

        m_xgb = xgb.XGBRegressor(**xgb_cfg)
        m_xgb.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        cv_maes_xgb.append(float(mean_absolute_error(y_train[va_idx], m_xgb.predict(X_train.iloc[va_idx]))))

    final_lgb = lgb.LGBMRegressor(**lgb_cfg)
    final_lgb.fit(X_train, y_train)

    final_xgb = xgb.XGBRegressor(**xgb_cfg)
    final_xgb.fit(X_train, y_train)

    pred_lgb = final_lgb.predict(X_test)
    pred_xgb = final_xgb.predict(X_test)
    pred_ens = 0.5 * pred_lgb + 0.5 * pred_xgb

    abs_true = test_df["lap_time_sec"].values
    base_test = test_df["circuit_base_pace"].values

    def _eval(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        return {
            "mae_sec": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "rmse_sec": round(float(root_mean_squared_error(y_true, y_pred)), 4),
            "r2": round(float(r2_score(y_true, y_pred)), 4),
            "r2_lap_time": round(float(r2_score(abs_true, base_test + y_pred)), 4),
        }

    metrics = {
        "split_protocol": f"Season holdout (train<={actual_test_season - 1}, test=={actual_test_season}) + {n_group_splits}-fold GroupKFold by race_weekend_id",
        "train_seasons": train_seasons,
        "test_season": actual_test_season,
        "train_clean_laps": int(len(train_df)),
        "test_clean_laps": int(len(test_df)),
        "train_weekends": int(train_df["race_weekend_id"].nunique()),
        "test_weekends": int(test_df["race_weekend_id"].nunique()),
        "lightgbm": {
            **_eval(y_test, pred_lgb),
            "cv_groupkfold_mae_sec": round(float(np.mean(cv_maes_lgb)), 4),
        },
        "xgboost": {
            **_eval(y_test, pred_xgb),
            "cv_groupkfold_mae_sec": round(float(np.mean(cv_maes_xgb)), 4),
        },
        "ensemble": _eval(y_test, pred_ens),
    }

    sample_n = min(500, len(X_test))
    X_shap = X_test.sample(n=sample_n, random_state=42)
    explainer = shap.TreeExplainer(final_lgb)
    shap_vals = explainer.shap_values(X_shap)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_importance = sorted(
        [
            {"feature": col, "mean_abs_shap": round(float(val), 5)}
            for col, val in zip(LAP_TIME_FEATURE_COLS, mean_abs_shap)
        ],
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    circuit_base_pace = clean_df.groupby("circuit")["circuit_base_pace"].median().to_dict()
    # Map common short aliases alongside circuitRef
    alias_map = {
        "albert_park": "melbourne",
        "americas": "austin",
        "catalunya": "barcelona",
        "marina_bay": "singapore",
        "vegas": "las_vegas",
        "yas_marina": "abu_dhabi",
    }
    base_map = {str(k): float(v) for k, v in circuit_base_pace.items()}
    for cref, short in alias_map.items():
        if cref in base_map and short not in base_map:
            base_map[short] = base_map[cref]

    has_native = bool((clean_df["compound"] != "UNKNOWN").mean() > 0.3)

    return LapTimeModelBundle(
        lgb_model=final_lgb,
        xgb_model=final_xgb,
        feature_cols=LAP_TIME_FEATURE_COLS,
        metrics=metrics,
        shap_importance=shap_importance,
        circuit_base_pace=base_map,
        has_native_compounds=has_native,
        best_model_name="ensemble",
    )
