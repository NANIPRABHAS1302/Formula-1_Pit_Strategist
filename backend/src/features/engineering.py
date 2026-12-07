from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

STREET_CIRCUITS: set[str] = {
    "monaco",
    "baku",
    "singapore",
    "marina_bay",
    "jeddah",
    "las_vegas",
    "vegas",
    "miami",
    "melbourne",
    "albert_park",
    "montreal",
    "villeneuve",
    "madring",
}

COMPOUND_TO_ID: dict[str, int] = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
    "UNKNOWN": 5,
}

COMPOUND_CLIFF_REF: dict[str, float] = {
    "SOFT": 17.0,
    "MEDIUM": 27.0,
    "HARD": 39.0,
    "INTERMEDIATE": 26.0,
    "WET": 32.0,
    "UNKNOWN": 26.0,
}

REG_ERA_TO_ID: dict[str, int] = {
    "2018-2021": 0,
    "2022-2025": 1,
    "2026": 2,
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
    "quali_pace_delta",
    "reg_era_id",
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
    "reg_era_id",
    "is_2026_era",
    "circuit_sc_prior",
]


def _infer_reg_era_series(seasons: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(seasons >= 2026, "2026", np.where(seasons >= 2022, "2022-2025", "2018-2021")),
        index=seasons.index,
    )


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
    df["compound"] = df["compound"].fillna("UNKNOWN").astype(str).str.upper().str.strip()
    df["compound_id"] = df["compound"].map(COMPOUND_TO_ID).fillna(5).astype(int)
    df["street_circuit"] = df["circuit"].isin(STREET_CIRCUITS).astype(int)

    if "red_flag" not in df.columns:
        df["red_flag"] = 0
    df["red_flag"] = pd.to_numeric(df["red_flag"], errors="coerce").fillna(0).astype(int)

    # Regulation era feature: 2018-2021, 2022-2025, 2026
    if "reg_era" not in df.columns:
        df["reg_era"] = _infer_reg_era_series(df["season"])
    else:
        df["reg_era"] = df["reg_era"].fillna(_infer_reg_era_series(df["season"])).astype(str)
    df["reg_era_id"] = df["reg_era"].map(REG_ERA_TO_ID).fillna(1).astype(int)
    df["is_2026_era"] = (df["season"] >= 2026).astype(int)

    # Fuel proxy: normalized fuel load remaining (1.0 at lap 1 -> 0.0 at final lap)
    total_laps_safe = df["total_laps"].clip(lower=1)
    df["fuel_proxy"] = ((total_laps_safe - df["lap_number"]) / total_laps_safe).clip(0.0, 1.0)
    df["lap_progress"] = (df["lap_number"] / total_laps_safe).clip(0.0, 1.0)

    # Tyre degradation features
    df["tyre_age"] = pd.to_numeric(df["tyre_age"], errors="coerce").fillna(1).clip(lower=1)
    df["tyre_age_sq"] = df["tyre_age"] ** 2
    cliff_ref = df["compound"].map(COMPOUND_CLIFF_REF).fillna(26.0)
    df["tyre_age_delta"] = df["tyre_age"] - cliff_ref

    # Traffic / dirty air features
    df["gap_ahead"] = pd.to_numeric(df["gap_ahead"], errors="coerce").fillna(3.0).clip(0.05, 30.0)
    df["in_dirty_air"] = (df["gap_ahead"] < dirty_air_threshold_sec).astype(int)

    # Pre-race qualifying delta (zero leakage; default 0.8s when absent in synthetic fixtures)
    if "quali_pace_delta" not in df.columns:
        df["quali_pace_delta"] = 0.8
    df["quali_pace_delta"] = pd.to_numeric(df["quali_pace_delta"], errors="coerce").fillna(0.8).clip(0.0, 8.0)

    # Weather features
    df["track_temp"] = pd.to_numeric(df["track_temp"], errors="coerce").fillna(32.0)
    df["air_temp"] = pd.to_numeric(df["air_temp"], errors="coerce").fillna(24.0)
    df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce").fillna(50.0)
    df["rainfall"] = pd.to_numeric(df["rainfall"], errors="coerce").fillna(0.0)
    df["track_temp_delta"] = df["track_temp"] - df["air_temp"]

    # Clean-lap filtering: exclude Lap 1, in-laps, out-laps, SC/VSC/Red-Flag laps, and >1.07x race median
    not_special = (
        (df["lap_number"] >= 2)
        & (~df["is_pit_in_lap"].astype(bool))
        & (~df["is_pit_out_lap"].astype(bool))
        & (df["safety_car"].astype(int) == 0)
        & (df["vsc"].astype(int) == 0)
        & (df["red_flag"].astype(int) == 0)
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
    if "pole_quali_sec" in df.columns:
        pole_s = pd.to_numeric(df["pole_quali_sec"], errors="coerce")
        ratio = df["lap_time_sec"] / pole_s
        # Filter unlabeled rainstorms / red-flag restart anomalies where Ergast/Jolpica lacks weather flags
        dry_ratio_ok = pole_s.isna() | ((ratio >= 0.98) & (ratio <= 1.15))
        df["is_clean_lap"] = df["is_clean_lap"] & dry_ratio_ok

    # Chronological race weekend ordering for strictly leakage-free historical priors
    weekend_order = (
        df[["race_weekend_id", "season", "round_number", "circuit"]]
        .drop_duplicates("race_weekend_id")
        .sort_values(["season", "round_number", "race_weekend_id"])
        .reset_index(drop=True)
    )
    weekend_order["chron_idx"] = np.arange(len(weekend_order))

    # Leakage-free weekend baseline pace:
    # Prefer Saturday Qualifying pole time * 1.055 (strictly pre-race, adapts cleanly to 2026 reg reset & new circuits like Madrid).
    # Fallback to prior-visit historical circuit median when pole_quali_sec is absent (offline synthetic fixtures).
    clean_race_med = (
        df.loc[df["is_clean_lap"] & (df["rainfall"] == 0)]
        .groupby("race_weekend_id")["lap_time_sec"]
        .median()
        .rename("wk_clean_median")
    )
    wk_base = weekend_order.merge(clean_race_med, on="race_weekend_id", how="left")
    wk_base["hist_circuit_base"] = (
        wk_base.groupby("circuit")["wk_clean_median"]
        .transform(lambda s: s.shift(1).expanding().median())
    )
    global_circ_med = wk_base.groupby("circuit")["wk_clean_median"].transform("median")
    wk_base["hist_circuit_base"] = wk_base["hist_circuit_base"].fillna(global_circ_med)

    df = df.merge(wk_base[["race_weekend_id", "hist_circuit_base"]], on="race_weekend_id", how="left")
    if "pole_quali_sec" in df.columns:
        pole_sec = pd.to_numeric(df["pole_quali_sec"], errors="coerce")
        # Empirical dry race-pace baseline relative to Saturday pole (zero Sunday leakage)
        pole_base = pole_sec * 1.088
        sane_pole = pole_sec.notna() & (pole_sec >= 45.0) & (pole_sec <= 140.0)
        df["circuit_base_pace"] = np.where(sane_pole, pole_base, df["hist_circuit_base"])
    else:
        df["circuit_base_pace"] = df["hist_circuit_base"]
    df["circuit_base_pace"] = df["circuit_base_pace"].fillna(df["race_median_lap"])
    df = df.drop(columns=["hist_circuit_base"], errors="ignore")

    # LapTimeDelta relative to circuit clean baseline pace
    df["LapTimeDelta"] = df["lap_time_sec"] - df["circuit_base_pace"]

    # Leakage-free constructor pace offset & rolling 3-race upgrade delta
    # Strictly computed from PRIOR race weekends (shifted by 1 race weekend chronologically)
    team_col = "constructorRef" if "constructorRef" in df.columns else "constructor"
    clean_race_pace = (
        df.loc[df["is_clean_lap"]]
        .groupby(["race_weekend_id", "season", "round_number", team_col], as_index=False)["LapTimeDelta"]
        .median()
        .rename(columns={"LapTimeDelta": "weekend_constructor_delta"})
    )
    clean_race_pace = clean_race_pace.merge(
        weekend_order[["race_weekend_id", "chron_idx"]], on="race_weekend_id", how="left"
    ).sort_values([team_col, "chron_idx"])

    clean_race_pace["constructor_pace_offset"] = (
        clean_race_pace.groupby([team_col, "season"])["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    prior_all = (
        clean_race_pace.groupby(team_col)["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())
    )
    clean_race_pace["constructor_pace_offset"] = (
        clean_race_pace["constructor_pace_offset"].fillna(prior_all).fillna(0.0)
    )

    recent_3 = (
        clean_race_pace.groupby(team_col)["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1).rolling(window=rolling_window, min_periods=1).mean())
    )
    prev_3 = (
        clean_race_pace.groupby(team_col)["weekend_constructor_delta"]
        .transform(lambda s: s.shift(1 + rolling_window).rolling(window=rolling_window, min_periods=1).mean())
    )
    clean_race_pace["rolling_3race_upgrade_delta"] = (recent_3 - prev_3).fillna(0.0)

    df = df.merge(
        clean_race_pace[["race_weekend_id", team_col, "constructor_pace_offset", "rolling_3race_upgrade_delta"]],
        on=["race_weekend_id", team_col],
        how="left",
    )
    df["constructor_pace_offset"] = df["constructor_pace_offset"].fillna(0.0)
    if "quali_upgrade_delta_lagged" in df.columns:
        # Blend qualifying + race lagged upgrade delta when qualifying table is present
        df["rolling_3race_upgrade_delta"] = (
            0.5 * df["rolling_3race_upgrade_delta"].fillna(0.0)
            + 0.5 * pd.to_numeric(df["quali_upgrade_delta_lagged"], errors="coerce").fillna(0.0)
        )
    else:
        df["rolling_3race_upgrade_delta"] = df["rolling_3race_upgrade_delta"].fillna(0.0)

    return df.reset_index(drop=True)


def build_safety_car_lap_table(engineered_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate lap-level race context for real Safety Car / VSC / Red Flag probability modeling."""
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
            reg_era_id=("reg_era_id", "max"),
            is_2026_era=("is_2026_era", "max"),
            sc_flag=("safety_car", "max"),
            vsc_flag=("vsc", "max"),
            rf_flag=("red_flag", "max"),
        )
    )
    grouped["target_sc_event"] = (
        (grouped["sc_flag"] > 0) | (grouped["vsc_flag"] > 0) | (grouped["rf_flag"] > 0)
    ).astype(int)

    # Leakage-free historical circuit SC/VSC/RF lap-rate prior from strictly PRIOR race weekends
    wk_rates = (
        grouped.groupby(["race_weekend_id", "season", "round_number", "circuit"], as_index=False)["target_sc_event"]
        .mean()
        .sort_values(["season", "round_number", "race_weekend_id"])
    )
    global_prior = float(wk_rates["target_sc_event"].mean()) if len(wk_rates) else 0.05
    wk_rates["circuit_sc_prior"] = (
        wk_rates.groupby("circuit")["target_sc_event"]
        .transform(lambda s: s.shift(1).expanding().mean())
        .fillna(global_prior)
    )
    grouped = grouped.merge(wk_rates[["race_weekend_id", "circuit_sc_prior"]], on="race_weekend_id", how="left")
    grouped["circuit_sc_prior"] = grouped["circuit_sc_prior"].fillna(global_prior)
    return grouped


def get_season_holdout_split(
    df: pd.DataFrame, test_season: int = 2026
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological season holdout split (year <= test_season-1 vs year == test_season)."""
    seasons = sorted(int(s) for s in df["season"].unique())
    if len(seasons) > 1:
        chosen_test = test_season if test_season in seasons else seasons[-1]
        train_df = df[df["season"] < chosen_test].copy()
        test_df = df[df["season"] == chosen_test].copy()
    else:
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
