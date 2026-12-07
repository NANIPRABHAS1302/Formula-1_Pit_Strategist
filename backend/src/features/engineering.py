from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

STREET_CIRCUITS: set[str] = {
    "monaco",
    "baku",
    "singapore",
    "jeddah",
    "las_vegas",
    "miami",
    "melbourne",
    "montreal",
}

COMPOUND_TO_ID: dict[str, int] = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
}

COMPOUND_CLIFF_REF: dict[str, float] = {
    "SOFT": 17.0,
    "MEDIUM": 27.0,
    "HARD": 39.0,
    "INTERMEDIATE": 26.0,
    "WET": 32.0,
}

LAP_TIME_FEATURE_COLS: list[str] = [
    "lap_number",
    "fuel_proxy",
    "tyre_age",
    "tyre_age_sq",
    "tyre_age_delta",
    "compound_id",
    "stint_number",
    "gap_ahead",
    "in_dirty_air",
    "street_circuit",
    "track_temp",
    "air_temp",
    "humidity",
    "rainfall",
    "track_temp_delta",
    "constructor_pace_offset",
    "rolling_3race_upgrade_delta",
    "is_2026_era",
    "circuit_base_pace",
]

SAFETY_CAR_FEATURE_COLS: list[str] = [
    "lap_progress",
    "lap_number",
    "street_circuit",
    "rainfall",
    "track_temp",
    "humidity",
    "close_pack_ratio",
    "mean_tyre_age",
    "pit_window_active",
    "is_2026_era",
]


def engineer_features(
    raw_df: pd.DataFrame,
    max_clean_lap_ratio: float = 1.07,
    dirty_air_threshold_sec: float = 1.2,
    rolling_window: int = 3,
) -> pd.DataFrame:
    """Build leakage-free lap-level features and clean-lap indicators."""
    df = raw_df.copy()

    # Standardize key fields
    df["circuit"] = df["circuit"].astype(str).str.lower().str.strip()
    df["compound"] = df["compound"].astype(str).str.upper().str.strip()
    df["compound_id"] = df["compound"].map(COMPOUND_TO_ID).fillna(1).astype(int)
    df["street_circuit"] = df["circuit"].isin(STREET_CIRCUITS).astype(int)

    # Regulation era feature (2022-2025 ground effect vs 2026 active aero / 50-50 MGU-K)
    df["reg_era"] = np.where(df["season"] >= 2026, "2026", "2022-2025")
    df["is_2026_era"] = (df["season"] >= 2026).astype(int)

    # Fuel proxy: normalized fuel load remaining (1.0 at lap 1 -> 0.0 at final lap)
    total_laps_safe = df["total_laps"].clip(lower=1)
    df["fuel_proxy"] = ((total_laps_safe - df["lap_number"]) / total_laps_safe).clip(0.0, 1.0)
    df["lap_progress"] = (df["lap_number"] / total_laps_safe).clip(0.0, 1.0)

    # Tyre degradation features
    df["tyre_age"] = pd.to_numeric(df["tyre_age"], errors="coerce").fillna(1).clip(lower=1)
    df["tyre_age_sq"] = df["tyre_age"] ** 2
    cliff_ref = df["compound"].map(COMPOUND_CLIFF_REF).fillna(27.0)
    df["tyre_age_delta"] = df["tyre_age"] - cliff_ref

    # Traffic / dirty air features
    df["gap_ahead"] = pd.to_numeric(df["gap_ahead"], errors="coerce").fillna(3.0).clip(0.05, 30.0)
    df["in_dirty_air"] = (df["gap_ahead"] < dirty_air_threshold_sec).astype(int)

    # Weather features
    df["track_temp"] = pd.to_numeric(df["track_temp"], errors="coerce").fillna(32.0)
    df["air_temp"] = pd.to_numeric(df["air_temp"], errors="coerce").fillna(24.0)
    df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce").fillna(50.0)
    df["rainfall"] = pd.to_numeric(df["rainfall"], errors="coerce").fillna(0.0)
    df["track_temp_delta"] = df["track_temp"] - df["air_temp"]

    # Clean-lap filtering: exclude Lap 1, in-laps, out-laps, SC/VSC laps, and >1.07x race median
    not_special = (
        (df["lap_number"] >= 2)
        & (~df["is_pit_in_lap"].astype(bool))
        & (~df["is_pit_out_lap"].astype(bool))
        & (df["safety_car"].astype(int) == 0)
        & (df["vsc"].astype(int) == 0)
    )
    race_medians = (
        df.loc[not_special]
        .groupby("race_weekend_id")["lap_time_sec"]
        .median()
        .rename("race_median_lap")
    )
    df = df.merge(race_medians, on="race_weekend_id", how="left")
    fallback_median = df.groupby("race_weekend_id")["lap_time_sec"].transform("median")
    df["race_median_lap"] = df["race_median_lap"].fillna(fallback_median)

    df["is_clean_lap"] = (
        not_special
        & (df["lap_time_sec"] <= df["race_median_lap"] * max_clean_lap_ratio)
        & (df["lap_time_sec"] >= df["race_median_lap"] * 0.85)
    )

    # Circuit baseline pace computed cleanly per circuit (historical median across clean dry laps)
    clean_dry = df.loc[df["is_clean_lap"] & (df["rainfall"] == 0)]
    circuit_base = clean_dry.groupby("circuit")["lap_time_sec"].median().rename("circuit_base_pace")
    df = df.merge(circuit_base, on="circuit", how="left")
    df["circuit_base_pace"] = df["circuit_base_pace"].fillna(df["race_median_lap"])

    # LapTimeDelta relative to circuit clean baseline pace
    df["LapTimeDelta"] = df["lap_time_sec"] - df["circuit_base_pace"]

    # Leakage-free constructor pace offset & rolling 3-race upgrade delta
    # Strictly computed from PRIOR race weekends (shifted by 1 race weekend within season/chronological order)
    weekend_order = (
        df[["race_weekend_id", "season", "round_number"]]
        .drop_duplicates()
        .sort_values(["season", "round_number", "race_weekend_id"])
        .reset_index(drop=True)
    )
    weekend_order["chron_idx"] = np.arange(len(weekend_order))

    clean_race_pace = (
        df.loc[df["is_clean_lap"]]
        .groupby(["race_weekend_id", "season", "round_number", "constructor"], as_index=False)["LapTimeDelta"]
        .median()
        .rename(columns={"LapTimeDelta": "weekend_constructor_delta"})
    )
    clean_race_pace = clean_race_pace.merge(
        weekend_order[["race_weekend_id", "chron_idx"]], on="race_weekend_id", how="left"
    ).sort_values(["constructor", "chron_idx"])

    # Lagged expanding pace offset (strictly prior races)
    clean_race_pace["constructor_pace_offset"] = (
        clean_race_pace.groupby(["constructor", "season"])["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    # Fill round 1 with prior season final average, else 0.0
    prior_all = (
        clean_race_pace.groupby("constructor")["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())
    )
    clean_race_pace["constructor_pace_offset"] = (
        clean_race_pace["constructor_pace_offset"].fillna(prior_all).fillna(0.0)
    )

    # Rolling 3-race upgrade delta: recent 3-race lagged mean minus earlier 3-race lagged mean (negative = faster!)
    recent_3 = (
        clean_race_pace.groupby("constructor")["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1).rolling(window=rolling_window, min_periods=1).mean())
    )
    prev_3 = (
        clean_race_pace.groupby("constructor")["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1 + rolling_window).rolling(window=rolling_window, min_periods=1).mean())
    )
    clean_race_pace["rolling_3race_upgrade_delta"] = (recent_3 - prev_3).fillna(0.0)

    df = df.merge(
        clean_race_pace[["race_weekend_id", "constructor", "constructor_pace_offset", "rolling_3race_upgrade_delta"]],
        on=["race_weekend_id", "constructor"],
        how="left",
    )
    df["constructor_pace_offset"] = df["constructor_pace_offset"].fillna(0.0)
    df["rolling_3race_upgrade_delta"] = df["rolling_3race_upgrade_delta"].fillna(0.0)

    return df.reset_index(drop=True)


def build_safety_car_lap_table(engineered_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate lap-level race context for Safety Car / VSC probability modeling."""
    grouped = (
        engineered_df.groupby(["race_weekend_id", "season", "round_number", "circuit", "lap_number"], as_index=False)
        .agg(
            lap_progress=("lap_progress", "mean"),
            street_circuit=("street_circuit", "max"),
            rainfall=("rainfall", "max"),
            track_temp=("track_temp", "mean"),
            humidity=("humidity", "mean"),
            close_pack_ratio=("in_dirty_air", "mean"),
            mean_tyre_age=("tyre_age", "mean"),
            pit_window_active=("is_pit_in_lap", "mean"),
            is_2026_era=("is_2026_era", "max"),
            sc_or_vsc=("safety_car", "max"),
            vsc_flag=("vsc", "max"),
        )
    )
    grouped["target_sc_event"] = ((grouped["sc_or_vsc"] > 0) | (grouped["vsc_flag"] > 0)).astype(int)
    return grouped


def get_season_holdout_split(
    df: pd.DataFrame, test_season: int = 2025
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological season holdout split with zero race-weekend leakage."""
    seasons = sorted(df["season"].unique())
    if test_season in seasons and len(seasons) > 1:
        train_df = df[df["season"] < test_season].copy()
        test_df = df[df["season"] == test_season].copy()
    else:
        # Fallback to holding out last 20% of race weekends chronologically
        weekends = (
            df[["race_weekend_id", "season", "round_number"]]
            .drop_duplicates()
            .sort_values(["season", "round_number", "race_weekend_id"])["race_weekend_id"]
            .tolist()
        )
        split_idx = max(1, int(len(weekends) * 0.8))
        train_ids = set(weekends[:split_idx])
        train_df = df[df["race_weekend_id"].isin(train_ids)].copy()
        test_df = df[~df["race_weekend_id"].isin(train_ids)].copy()

    assert set(train_df["race_weekend_id"]).isdisjoint(
        set(test_df["race_weekend_id"])
    ), "Data leakage detected: overlapping race_weekend_id between train and test!"
    return train_df, test_df


def get_group_kfold_splits(
    df: pd.DataFrame, n_splits: int = 5
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Strict GroupKFold iterator grouped by race_weekend_id."""
    unique_groups = df["race_weekend_id"].nunique()
    actual_splits = max(2, min(n_splits, unique_groups))
    gkf = GroupKFold(n_splits=actual_splits)
    return gkf.split(df, groups=df["race_weekend_id"])
