from __future__ import annotations

import pandas as pd

from src.data.sample_generator import generate_compact_sample
from src.features.engineering import (
    LAP_TIME_FEATURE_COLS,
    STREET_CIRCUITS,
    engineer_features,
    get_group_kfold_splits,
    get_season_holdout_split,
)


def test_clean_lap_filtering_removes_pit_sc_and_lap1() -> None:
    raw = generate_compact_sample(seed=7)
    feat = engineer_features(raw)

    clean = feat[feat["is_clean_lap"]]
    assert len(clean) > 0
    assert (clean["lap_number"] >= 2).all()
    assert (~clean["is_pit_in_lap"]).all()
    assert (~clean["is_pit_out_lap"]).all()
    assert (clean["safety_car"] == 0).all()
    assert (clean["vsc"] == 0).all()


def test_feature_columns_fuel_proxy_and_street_tags() -> None:
    raw = generate_compact_sample(seed=11)
    feat = engineer_features(raw)

    for col in LAP_TIME_FEATURE_COLS:
        assert col in feat.columns, f"Missing engineered column: {col}"
        assert feat[col].notna().all(), f"NaN found in feature column: {col}"

    assert feat["fuel_proxy"].between(0.0, 1.0).all()
    # Fuel proxy decreases as lap_number increases within a race
    first_race = feat[feat["race_weekend_id"] == feat["race_weekend_id"].iloc[0]]
    by_lap = first_race.groupby("lap_number")["fuel_proxy"].mean()
    assert by_lap.iloc[0] > by_lap.iloc[-1]

    for circuit in feat["circuit"].unique():
        expected_flag = 1 if circuit in STREET_CIRCUITS else 0
        assert (feat.loc[feat["circuit"] == circuit, "street_circuit"] == expected_flag).all()

    assert set(feat["reg_era"].unique()).issubset({"2022-2025", "2026"})


def test_no_race_weekend_leakage_in_splits() -> None:
    raw = generate_compact_sample(seed=19)
    feat = engineer_features(raw)

    train_df, test_df = get_season_holdout_split(feat, test_season=2025)
    assert len(train_df) > 0 and len(test_df) > 0
    assert set(train_df["race_weekend_id"]).isdisjoint(set(test_df["race_weekend_id"]))
    assert (train_df["season"] < 2025).all()
    assert (test_df["season"] == 2025).all()

    for tr_idx, va_idx in get_group_kfold_splits(train_df, n_splits=3):
        tr_groups = set(train_df.iloc[tr_idx]["race_weekend_id"])
        va_groups = set(train_df.iloc[va_idx]["race_weekend_id"])
        assert tr_groups.isdisjoint(va_groups)
