from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data.build_dataset import ROOT_DIR, build_dataset
from src.models.lap_time_model import train_lap_time_models
from src.models.safety_car_model import train_safety_car_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_config() -> dict[str, Any]:
    with (ROOT_DIR / "config" / "config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def update_metrics_report(updates: dict[str, Any], report_path: Path) -> dict[str, Any]:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    current: dict[str, Any] = {}
    if report_path.exists():
        try:
            current = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = {}
    current.update(updates)
    current["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def train_all_models() -> dict[str, Any]:
    cfg = load_config()
    processed_path = ROOT_DIR / cfg["data"]["processed_dataset"]
    if not processed_path.exists():
        logger.info("Processed dataset not found; generating now...")
        df, _ = build_dataset(offline=True)
    else:
        df = pd.read_parquet(processed_path)

    models_dir = ROOT_DIR / cfg["models"]["artifacts_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    test_season = int(cfg["models"].get("lap_time_test_season", 2025))
    n_splits = int(cfg["models"].get("n_group_splits", 5))

    logger.info("Training LightGBM & XGBoost lap-time models (holdout season %d)...", test_season)
    lap_bundle = train_lap_time_models(
        df,
        test_season=test_season,
        n_group_splits=n_splits,
        lgb_params=cfg["models"].get("lightgbm"),
        xgb_params=cfg["models"].get("xgboost"),
    )
    lap_bundle_path = models_dir / "lap_time_bundle.joblib"
    lap_bundle.save(lap_bundle_path)
    logger.info(
        "Lap-time Ensemble MAE=%.4fs RMSE=%.4fs R2=%.4f",
        lap_bundle.metrics["ensemble"]["mae_sec"],
        lap_bundle.metrics["ensemble"]["rmse_sec"],
        lap_bundle.metrics["ensemble"]["r2"],
    )

    logger.info("Training calibrated Safety Car / VSC classifier...")
    sc_cfg = cfg["models"].get("safety_car", {})
    sc_bundle = train_safety_car_model(
        df,
        test_season=test_season,
        calibration_method=str(sc_cfg.get("calibration_method", "isotonic")),
    )
    sc_bundle_path = models_dir / "safety_car_bundle.joblib"
    sc_bundle.save(sc_bundle_path)
    logger.info(
        "Safety Car Classifier Brier=%.5f ROC-AUC=%.4f",
        sc_bundle.metrics["brier_score"],
        sc_bundle.metrics["roc_auc"],
    )

    report_path = ROOT_DIR / cfg["models"]["reports_path"]
    summary = update_metrics_report(
        {
            "dataset": {
                "total_laps": int(len(df)),
                "clean_laps": int(df["is_clean_lap"].sum()),
                "seasons": sorted(int(s) for s in df["season"].unique()),
                "race_weekends": int(df["race_weekend_id"].nunique()),
                "circuits": int(df["circuit"].nunique()),
            },
            "lap_time_model": lap_bundle.metrics,
            "shap_top_features": lap_bundle.shap_importance[:10],
            "safety_car_model": sc_bundle.metrics,
            "safety_car_calibration_bins": sc_bundle.calibration_bins,
        },
        report_path,
    )
    logger.info("Updated real metrics report at %s", report_path)
    return summary


if __name__ == "__main__":
    train_all_models()
