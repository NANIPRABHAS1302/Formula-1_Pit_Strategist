from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.data.kaggle_loader import has_kaggle_datasets, load_real_f1_dataset
from src.data.openf1_loader import OpenF1Client
from src.data.sample_generator import generate_compact_sample, generate_synthetic_f1_dataset
from src.features.engineering import engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]


def load_config() -> dict[str, Any]:
    cfg_path = ROOT_DIR / "config" / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def try_fetch_live_openf1(seasons: list[int], max_races_per_season: int = 2) -> pd.DataFrame:
    """Attempt live zero-auth OpenF1 fetch for recent race sessions with graceful fallback."""
    frames: list[pd.DataFrame] = []
    with OpenF1Client() as client:
        for season in seasons:
            sessions = client.get_sessions(year=season, session_name="Race")
            if sessions.empty or "session_key" not in sessions.columns:
                continue
            for idx, row in sessions.head(max_races_per_season).iterrows():
                sk = int(row["session_key"])
                circuit = str(row.get("circuit_short_name", f"circuit_{sk}")).lower().replace(" ", "_")
                logger.info("Fetching OpenF1 race session %s (%s %s)", sk, season, circuit)
                bundle = client.fetch_race_session_bundle(sk, season=season, round_number=int(idx) + 1, circuit_key=circuit)
                if not bundle.empty:
                    frames.append(bundle)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_dataset(offline: bool = False, live: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build clean processed Parquet dataset, prioritizing real Kaggle 2018-2026 F1 data."""
    cfg = load_config()
    seed = int(cfg["project"].get("random_seed", 42))
    feat_cfg = cfg.get("features", {})
    data_source = "synthetic_physics_fallback"
    real_metadata: dict[str, Any] = {}

    if not offline and has_kaggle_datasets():
        logger.info("Found local Kaggle F1 1950-2026 + Race Events CSVs; loading 2018-2026 modern era...")
        combined_raw, real_metadata = load_real_f1_dataset(min_year=2018, max_year=2026)
        data_source = str(real_metadata.get("data_source", "kaggle_1950_2026_plus_race_events"))
        logger.info(
            "Loaded %d real laps across %d races (SC=%d, VSC=%d, RedFlag=%d laps)",
            len(combined_raw),
            real_metadata["total_races"],
            real_metadata["sc_laps_tagged"],
            real_metadata["vsc_laps_tagged"],
            real_metadata["red_flag_laps_tagged"],
        )
        meta_path = ROOT_DIR / cfg["data"]["sample_dir"] / "real_circuit_telemetry.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(real_metadata, indent=2), encoding="utf-8")
        logger.info("Saved real circuit/constructor operational priors to %s", meta_path)
    else:
        seasons = cfg["data"].get("seasons", [2023, 2024, 2025])
        raw_df = pd.DataFrame()
        if live and not offline:
            try:
                raw_df = try_fetch_live_openf1(seasons=seasons, max_races_per_season=2)
                if not raw_df.empty:
                    data_source = "openf1_plus_physics_fallback"
            except Exception as exc:
                logger.warning("Live OpenF1 ingestion unavailable (%s); using physics fallback", exc)
        synth_df = generate_synthetic_f1_dataset(
            seasons=seasons,
            circuits_per_season=12,
            drivers_per_race=12,
            seed=seed,
        )
        if not raw_df.empty:
            synth_df = synth_df[~synth_df["race_weekend_id"].isin(set(raw_df["race_weekend_id"]))]
            combined_raw = pd.concat([raw_df, synth_df], ignore_index=True)
        else:
            combined_raw = synth_df

    processed_df = engineer_features(
        combined_raw,
        max_clean_lap_ratio=float(feat_cfg.get("max_clean_lap_ratio", 1.07)),
        dirty_air_threshold_sec=float(feat_cfg.get("dirty_air_gap_threshold_sec", 1.2)),
        rolling_window=int(feat_cfg.get("rolling_upgrade_window", 3)),
    )
    processed_df["data_source"] = data_source

    processed_path = ROOT_DIR / cfg["data"]["processed_dataset"]
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_parquet(processed_path, index=False)
    logger.info(
        "Saved processed dataset (%d rows, %d clean laps, source=%s) to %s",
        len(processed_df),
        int(processed_df["is_clean_lap"].sum()),
        data_source,
        processed_path,
    )

    # Compact sample fixture committed for offline tests & CI
    sample_raw = generate_compact_sample(seed=seed)
    sample_df = engineer_features(sample_raw)
    sample_parquet = ROOT_DIR / cfg["data"]["sample_dataset"]
    sample_json = ROOT_DIR / cfg["data"]["sample_json"]
    sample_parquet.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_parquet(sample_parquet, index=False)
    sample_df.head(250).to_json(sample_json, orient="records", indent=2)
    logger.info("Saved compact sample fixture (%d rows) to %s", len(sample_df), sample_parquet)

    return processed_df, sample_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build F1 Pit Strategist race-level Parquet dataset.")
    parser.add_argument("--live", action="store_true", help="Attempt live OpenF1 API ingestion when Kaggle CSVs absent.")
    parser.add_argument("--offline", action="store_true", help="Force deterministic physics fallback without Kaggle/network.")
    args = parser.parse_args()
    build_dataset(offline=args.offline, live=args.live)


if __name__ == "__main__":
    main()
