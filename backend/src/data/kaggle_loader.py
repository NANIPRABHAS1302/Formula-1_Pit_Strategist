from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_F1_DIR = ROOT_DIR / "data" / "raw" / "kaggle" / "f1_1950_2026"
DEFAULT_EVENTS_DIR = ROOT_DIR / "data" / "raw" / "kaggle" / "race_events"
OPENF1_CACHE_DIR = ROOT_DIR / "data" / "raw" / "openf1_cache"

# Canonical mapping from Kaggle circuitRef to short API keys (preserving full circuitRef too)
CIRCUIT_REF_TO_SHORT: dict[str, str] = {
    "albert_park": "melbourne",
    "americas": "austin",
    "bahrain": "bahrain",
    "baku": "baku",
    "catalunya": "barcelona",
    "interlagos": "interlagos",
    "jeddah": "jeddah",
    "marina_bay": "singapore",
    "miami": "miami",
    "monaco": "monaco",
    "monza": "monza",
    "silverstone": "silverstone",
    "spa": "spa",
    "suzuka": "suzuka",
    "vegas": "las_vegas",
    "yas_marina": "abu_dhabi",
}

NON_MECHANICAL_STATUS_KEYWORDS: tuple[str, ...] = (
    "finished",
    "lap",
    "accident",
    "collision",
    "spun off",
    "disqualified",
    "did not qualify",
    "did not prequalify",
    "withdrew",
    "illness",
    "excluded",
    "damage",
    "debris",
    "puncture",
)

CIRCUIT_CLIMATE_PRIORS: dict[str, tuple[float, float, float]] = {
    # (track_temp_c, air_temp_c, humidity_pct)
    "bahrain": (31.5, 24.5, 42.0),
    "jeddah": (33.0, 26.5, 58.0),
    "albert_park": (29.0, 20.5, 55.0),
    "suzuka": (28.5, 20.0, 62.0),
    "shanghai": (27.5, 19.5, 60.0),
    "miami": (43.0, 29.0, 64.0),
    "imola": (31.0, 21.5, 52.0),
    "monaco": (37.0, 23.0, 58.0),
    "villeneuve": (31.0, 21.0, 56.0),
    "catalunya": (41.0, 26.5, 48.0),
    "red_bull_ring": (36.0, 23.5, 50.0),
    "silverstone": (27.0, 18.5, 65.0),
    "hungaroring": (44.0, 29.0, 44.0),
    "spa": (24.5, 17.5, 72.0),
    "zandvoort": (26.0, 18.5, 68.0),
    "monza": (39.5, 26.0, 46.0),
    "baku": (35.0, 24.0, 50.0),
    "marina_bay": (35.5, 30.0, 76.0),
    "americas": (38.0, 27.0, 48.0),
    "rodriguez": (39.0, 22.0, 38.0),
    "interlagos": (32.0, 22.5, 64.0),
    "vegas": (17.5, 13.5, 32.0),
    "losail": (32.5, 26.5, 54.0),
    "yas_marina": (31.5, 26.0, 52.0),
    "madring": (36.5, 25.0, 45.0),
}


def has_kaggle_datasets(
    f1_dir: Path = DEFAULT_F1_DIR,
    events_dir: Path = DEFAULT_EVENTS_DIR,
) -> bool:
    return (f1_dir / "races.csv").exists() and (f1_dir / "lap_times.csv").exists() and (events_dir / "safety_cars.csv").exists()


def _normalize_race_key(text: str) -> str:
    s = str(text).strip().lower()
    s = s.replace("são paulo", "brazilian").replace("sao paulo", "brazilian")
    s = re.sub(r"\s+in\s+malaysia$", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _parse_quali_time_sec(val: object) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s or s == r"\N":
        return np.nan
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) * 60.0 + float(parts[1])
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _parse_pit_duration_sec(series_ms: pd.Series, series_dur: pd.Series) -> pd.Series:
    ms = pd.to_numeric(series_ms, errors="coerce") / 1000.0
    dur = pd.to_numeric(series_dur, errors="coerce")
    return ms.fillna(dur)


def _is_mechanical_dnf(status_text: str) -> bool:
    low = str(status_text).strip().lower()
    if not low or low == r"\n":
        return False
    return not any(kw in low for kw in NON_MECHANICAL_STATUS_KEYWORDS)


def _assign_reg_era(year: int) -> str:
    if year >= 2026:
        return "2026"
    if year >= 2022:
        return "2022-2025"
    return "2018-2021"


def load_kaggle_tables(f1_dir: Path = DEFAULT_F1_DIR) -> dict[str, pd.DataFrame]:
    """Load all 12 core Kaggle Ergast/Jolpica F1 CSV tables."""
    table_names = [
        "races",
        "results",
        "qualifying",
        "lap_times",
        "pit_stops",
        "drivers",
        "constructors",
        "circuits",
        "status",
        "driver_standings",
        "constructor_standings",
        "constructor_results",
    ]
    tables: dict[str, pd.DataFrame] = {}
    for name in table_names:
        path = f1_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Expected Kaggle CSV not found: {path}")
        tables[name] = pd.read_csv(path, na_values=[r"\N", "NA", ""])
    return tables


def load_race_events_maps(
    races_df: pd.DataFrame,
    events_dir: Path = DEFAULT_EVENTS_DIR,
) -> tuple[dict[str, set[int]], dict[str, set[int]], dict[str, set[int]]]:
    """Map real Safety Car, VSC, and Red Flag laps keyed by race_weekend_id."""
    norm_to_weekend: dict[str, str] = {}
    for _, r in races_df.iterrows():
        raw_key = f"{int(r['year'])} {r['name']}"
        wk_id = str(r["race_weekend_id"])
        norm_to_weekend[_normalize_race_key(raw_key)] = wk_id
        # Also register raw lowercase key with exact original name
        norm_to_weekend[re.sub(r"[^a-z0-9]+", " ", raw_key.lower()).strip()] = wk_id

    sc_map: dict[str, set[int]] = {}
    vsc_map: dict[str, set[int]] = {}
    rf_map: dict[str, set[int]] = {}

    sc_path = events_dir / "safety_cars.csv"
    if sc_path.exists():
        sc_df = pd.read_csv(sc_path)
        for _, row in sc_df.iterrows():
            raw_race = str(row.get("Race", ""))
            wk = norm_to_weekend.get(re.sub(r"[^a-z0-9]+", " ", raw_race.lower()).strip()) or norm_to_weekend.get(
                _normalize_race_key(raw_race)
            )
            if not wk:
                continue
            dep = pd.to_numeric(row.get("Deployed"), errors="coerce")
            ret = pd.to_numeric(row.get("Retreated"), errors="coerce")
            full_laps = pd.to_numeric(row.get("FullLaps"), errors="coerce")
            if pd.isna(dep):
                continue
            start_lap = max(1, int(dep))
            if pd.notna(ret) and int(ret) >= start_lap:
                end_lap = int(ret)
            elif pd.notna(full_laps):
                end_lap = start_lap + max(1, int(full_laps))
            else:
                end_lap = start_lap + 2
            sc_map.setdefault(wk, set()).update(range(start_lap, end_lap + 1))

    rf_path = events_dir / "red_flags.csv"
    if rf_path.exists():
        rf_df = pd.read_csv(rf_path)
        for _, row in rf_df.iterrows():
            raw_race = str(row.get("Race", ""))
            wk = norm_to_weekend.get(re.sub(r"[^a-z0-9]+", " ", raw_race.lower()).strip()) or norm_to_weekend.get(
                _normalize_race_key(raw_race)
            )
            if not wk:
                continue
            lap_n = pd.to_numeric(row.get("Lap"), errors="coerce")
            if pd.notna(lap_n):
                ln = max(1, int(lap_n))
                rf_map.setdefault(wk, set()).update([ln, ln + 1])

    vsc_path = events_dir / "virtual_safety_car_estimates.json"
    if vsc_path.exists():
        vsc_raw = json.loads(vsc_path.read_text(encoding="utf-8"))
        if isinstance(vsc_raw, dict):
            for raw_race, lap_list in vsc_raw.items():
                wk = norm_to_weekend.get(re.sub(r"[^a-z0-9]+", " ", str(raw_race).lower()).strip()) or norm_to_weekend.get(
                    _normalize_race_key(str(raw_race))
                )
                if not wk or not isinstance(lap_list, list):
                    continue
                vsc_map.setdefault(wk, set()).update(int(x) for x in lap_list if isinstance(x, (int, float)))

    return sc_map, vsc_map, rf_map


def load_real_f1_dataset(
    min_year: int = 2018,
    max_year: int = 2026,
    f1_dir: Path = DEFAULT_F1_DIR,
    events_dir: Path = DEFAULT_EVENTS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build clean 2018-2026 lap-level dataset & real operational metadata from Kaggle F1 + Race Events.

    Joins entity references strictly via `driverRef`, `constructorRef`, and `circuitRef`.
    """
    tables = load_kaggle_tables(f1_dir)
    races = tables["races"].copy()
    circuits = tables["circuits"].copy()
    drivers = tables["drivers"].copy()
    constructors = tables["constructors"].copy()
    results = tables["results"].copy()
    qualifying = tables["qualifying"].copy()
    lap_times = tables["lap_times"].copy()
    pit_stops = tables["pit_stops"].copy()
    status = tables["status"].copy()
    constructor_standings = tables["constructor_standings"].copy()
    constructor_results = tables["constructor_results"].copy()
    driver_standings = tables["driver_standings"].copy()

    # Map races -> circuitRef (filter 2018-2026)
    races = races[(races["year"] >= min_year) & (races["year"] <= max_year)].copy()
    races = races.merge(
        circuits[["circuitId", "circuitRef", "name", "country"]].rename(columns={"name": "circuit_name"}),
        on="circuitId",
        how="left",
    )
    races["circuitRef"] = races["circuitRef"].astype(str).str.lower().str.strip()
    races["race_weekend_id"] = (
        races["year"].astype(int).astype(str)
        + "_R"
        + races["round"].astype(int).astype(str).str.zfill(2)
        + "_"
        + races["circuitRef"]
    )
    valid_race_ids = set(races["raceId"])

    # Attach canonical refs to results
    res = results[results["raceId"].isin(valid_race_ids)].copy()
    res = (
        res.merge(races[["raceId", "race_weekend_id", "year", "round", "circuitRef", "name"]], on="raceId", how="inner")
        .merge(drivers[["driverId", "driverRef", "code", "forename", "surname"]], on="driverId", how="left")
        .merge(constructors[["constructorId", "constructorRef", "name"]].rename(columns={"name": "constructor_name"}), on="constructorId", how="left")
        .merge(status[["statusId", "status"]], on="statusId", how="left")
    )
    res["driver_code"] = res["code"].fillna(res["driverRef"].str[:3].str.upper()).astype(str)

    # Qualifying pace delta per (race_weekend_id, driverRef) & constructor median quali delta (strictly pre-race!)
    quali = qualifying[qualifying["raceId"].isin(valid_race_ids)].copy()
    quali = (
        quali.merge(races[["raceId", "race_weekend_id", "year", "round", "circuitRef"]], on="raceId", how="inner")
        .merge(drivers[["driverId", "driverRef"]], on="driverId", how="left")
        .merge(constructors[["constructorId", "constructorRef"]], on="constructorId", how="left")
    )
    for qcol in ("q1", "q2", "q3"):
        quali[f"{qcol}_sec"] = quali[qcol].map(_parse_quali_time_sec)
    quali["best_quali_sec"] = quali[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)
    pole_by_race = quali.groupby("race_weekend_id")["best_quali_sec"].transform("min")
    quali["pole_quali_sec"] = pole_by_race
    quali["quali_pace_delta"] = (quali["best_quali_sec"] - pole_by_race).clip(0.0, 8.0)

    # Compute real rolling 3-race constructor upgrade delta from qualifying + race finish pace (strictly lagged!)
    weekend_order = (
        races[["race_weekend_id", "year", "round"]]
        .drop_duplicates()
        .sort_values(["year", "round", "race_weekend_id"])
        .reset_index(drop=True)
    )
    weekend_order["chron_idx"] = np.arange(len(weekend_order))

    team_quali = (
        quali.groupby(["race_weekend_id", "year", "round", "constructorRef"], as_index=False)["quali_pace_delta"]
        .median()
    )
    team_res = (
        res.groupby(["race_weekend_id", "year", "round", "constructorRef"], as_index=False)
        .agg(mean_finish_pos=("positionOrder", "mean"), team_race_points=("points", "sum"))
    )
    team_perf = team_res.merge(team_quali, on=["race_weekend_id", "year", "round", "constructorRef"], how="left")
    team_perf = team_perf.merge(weekend_order[["race_weekend_id", "chron_idx"]], on="race_weekend_id", how="left")
    team_perf = team_perf.sort_values(["constructorRef", "chron_idx"]).reset_index(drop=True)
    # Composite pace metric in seconds relative to field median qualifying + finish order
    field_med_q = team_perf.groupby("race_weekend_id")["quali_pace_delta"].transform("median")
    team_perf["team_quali_offset"] = (team_perf["quali_pace_delta"] - field_med_q).fillna(
        (team_perf["mean_finish_pos"] - 10.5) * 0.11
    )
    team_perf["quali_upgrade_delta_lagged"] = (
        team_perf.groupby("constructorRef")["team_quali_offset"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean() - s.shift(4).rolling(3, min_periods=1).mean())
        .fillna(0.0)
    )

    # Pit stops mapped by (race_weekend_id, driverRef)
    ps = pit_stops[pit_stops["raceId"].isin(valid_race_ids)].copy()
    ps = (
        ps.merge(races[["raceId", "race_weekend_id", "year", "circuitRef"]], on="raceId", how="inner")
        .merge(drivers[["driverId", "driverRef"]], on="driverId", how="left")
    )
    ps["pit_duration_sec"] = _parse_pit_duration_sec(ps["milliseconds"], ps["duration"])
    ps = ps.dropna(subset=["driverRef", "lap"])
    ps["lap"] = ps["lap"].astype(int)

    # Real circuit pit-lane loss times (median pit duration excluding red-flag/repair stops > 45s)
    valid_ps = ps[(ps["pit_duration_sec"] >= 14.0) & (ps["pit_duration_sec"] <= 42.0)]
    real_circuit_pit_loss = (
        valid_ps.groupby("circuitRef")["pit_duration_sec"].median().round(2).to_dict()
    )

    # Real constructor mechanical DNF rates (2022-2026 modern reliability window)
    res_modern = res[res["year"] >= 2022].copy()
    res_modern["is_mech_dnf"] = res_modern["status"].map(_is_mechanical_dnf)
    mech_dnf_by_constructor = (
        res_modern.groupby("constructorRef")["is_mech_dnf"].mean().round(4).to_dict()
    )

    # Real Safety Car, VSC, and Red Flag deployment maps
    sc_map, vsc_map, rf_map = load_race_events_maps(races, events_dir=events_dir)

    # Circuit-level SC/VSC/RF race occurrence rates (2018-2026)
    circuit_sc_counts: dict[str, list[int]] = {}
    for _, r in races.iterrows():
        wk = str(r["race_weekend_id"])
        cref = str(r["circuitRef"])
        has_event = int(bool(sc_map.get(wk)) or bool(rf_map.get(wk)))
        circuit_sc_counts.setdefault(cref, []).append(has_event)
    real_circuit_sc_rate = {
        cref: round(float(np.mean(vals)), 3) for cref, vals in circuit_sc_counts.items() if vals
    }

    # Load and enrich lap_times (2018-2026)
    laps = lap_times[lap_times["raceId"].isin(valid_race_ids)].copy()
    laps = (
        laps.merge(races[["raceId", "race_weekend_id", "year", "round", "circuitRef"]], on="raceId", how="inner")
        .merge(drivers[["driverId", "driverRef", "code"]], on="driverId", how="left")
    )
    laps = laps.merge(
        res[["race_weekend_id", "driverRef", "constructorRef", "constructor_name", "grid", "positionOrder"]].drop_duplicates(
            ["race_weekend_id", "driverRef"]
        ),
        on=["race_weekend_id", "driverRef"],
        how="left",
    )
    laps = laps.merge(
        quali[["race_weekend_id", "driverRef", "quali_pace_delta"]].drop_duplicates(["race_weekend_id", "driverRef"]),
        on=["race_weekend_id", "driverRef"],
        how="left",
    )
    pole_race_df = (
        quali.groupby("race_weekend_id", as_index=False)["pole_quali_sec"]
        .min()
    )
    laps = laps.merge(pole_race_df, on="race_weekend_id", how="left")
    laps = laps.merge(
        team_perf[["race_weekend_id", "constructorRef", "quali_upgrade_delta_lagged"]].drop_duplicates(
            ["race_weekend_id", "constructorRef"]
        ),
        on=["race_weekend_id", "constructorRef"],
        how="left",
    )

    laps["lap_number"] = laps["lap"].astype(int)
    laps["lap_time_sec"] = pd.to_numeric(laps["milliseconds"], errors="coerce") / 1000.0
    laps = laps.dropna(subset=["lap_time_sec", "driverRef", "constructorRef"]).copy()
    laps = laps[(laps["lap_time_sec"] >= 50.0) & (laps["lap_time_sec"] <= 360.0)].copy()

    # Total laps per race
    laps["total_laps"] = laps.groupby("race_weekend_id")["lap_number"].transform("max").astype(int)

    # Reconstruct pit in-laps, pit out-laps, stint_number, and tyre_age directly from pit_stops.csv
    ps_flags = ps[["race_weekend_id", "driverRef", "lap"]].drop_duplicates().copy()
    ps_flags["is_pit_in_lap"] = True
    ps_flags = ps_flags.rename(columns={"lap": "lap_number"})

    laps = laps.merge(ps_flags, on=["race_weekend_id", "driverRef", "lap_number"], how="left")
    laps["is_pit_in_lap"] = laps["is_pit_in_lap"].fillna(False).astype(bool)

    laps = laps.sort_values(["race_weekend_id", "driverRef", "lap_number"]).reset_index(drop=True)
    grp_drv = laps.groupby(["race_weekend_id", "driverRef"], sort=False)
    prev_pit_in = grp_drv["is_pit_in_lap"].shift(1).fillna(False).astype(bool)
    laps["is_pit_out_lap"] = prev_pit_in
    laps["stint_number"] = grp_drv["is_pit_out_lap"].cumsum().astype(int) + 1
    # Tyre age = laps completed on current stint (1 on first lap of stint)
    laps["tyre_age"] = laps.groupby(["race_weekend_id", "driverRef", "stint_number"]).cumcount() + 1

    # Reconstruct exact gap_ahead (seconds) from cumulative race milliseconds on each lap
    laps["cum_sec"] = grp_drv["lap_time_sec"].cumsum()
    laps = laps.sort_values(["race_weekend_id", "lap_number", "cum_sec"]).reset_index(drop=True)
    prev_car_cum = laps.groupby(["race_weekend_id", "lap_number"], sort=False)["cum_sec"].shift(1)
    laps["gap_ahead"] = (laps["cum_sec"] - prev_car_cum).fillna(8.0).clip(0.05, 30.0)

    # Attach real Safety Car, VSC, and Red Flag lap flags
    sc_pairs = {(wk, ln) for wk, lset in sc_map.items() for ln in lset}
    vsc_pairs = {(wk, ln) for wk, lset in vsc_map.items() for ln in lset}
    rf_pairs = {(wk, ln) for wk, lset in rf_map.items() for ln in lset}
    wk_lap_tuples = list(zip(laps["race_weekend_id"].tolist(), laps["lap_number"].tolist()))
    laps["safety_car"] = [1 if t in sc_pairs else 0 for t in wk_lap_tuples]
    laps["vsc"] = [1 if t in vsc_pairs else 0 for t in wk_lap_tuples]
    laps["red_flag"] = [1 if t in rf_pairs else 0 for t in wk_lap_tuples]

    # Default compound/weather (Ergast/Jolpica CSVs lack native compound & weather columns)
    laps["compound"] = "UNKNOWN"
    laps["track_temp"] = laps["circuitRef"].map(lambda c: CIRCUIT_CLIMATE_PRIORS.get(c, (32.0, 23.0, 52.0))[0])
    laps["air_temp"] = laps["circuitRef"].map(lambda c: CIRCUIT_CLIMATE_PRIORS.get(c, (32.0, 23.0, 52.0))[1])
    laps["humidity"] = laps["circuitRef"].map(lambda c: CIRCUIT_CLIMATE_PRIORS.get(c, (32.0, 23.0, 52.0))[2])
    laps["rainfall"] = 0.0

    # Optionally overlay cached OpenF1 compound/weather data when available locally
    if OPENF1_CACHE_DIR.exists():
        cache_files = sorted(OPENF1_CACHE_DIR.glob("*.parquet"))
        if cache_files:
            try:
                of1 = pd.concat([pd.read_parquet(p) for p in cache_files], ignore_index=True)
                needed = {"race_weekend_id", "driver", "lap_number", "compound", "track_temp", "air_temp", "humidity", "rainfall"}
                if needed.issubset(of1.columns):
                    of1_sub = of1[list(needed)].drop_duplicates(["race_weekend_id", "driver", "lap_number"])
                    laps["driver_code_tmp"] = laps["code"].fillna(laps["driverRef"].str[:3].str.upper())
                    laps = laps.merge(
                        of1_sub,
                        left_on=["race_weekend_id", "driver_code_tmp", "lap_number"],
                        right_on=["race_weekend_id", "driver", "lap_number"],
                        how="left",
                        suffixes=("", "_of1"),
                    )
                    for col in ("compound", "track_temp", "air_temp", "humidity", "rainfall"):
                        if f"{col}_of1" in laps.columns:
                            laps[col] = laps[f"{col}_of1"].fillna(laps[col])
                            laps = laps.drop(columns=[f"{col}_of1"])
                    laps = laps.drop(columns=["driver_code_tmp", "driver"], errors="ignore")
            except Exception as exc:
                logger.warning("Skipping OpenF1 cache overlay (%s)", exc)

    # Final normalized schema matching downstream feature engineering
    laps["season"] = laps["year"].astype(int)
    laps["round_number"] = laps["round"].astype(int)
    laps["circuit"] = laps["circuitRef"].astype(str)
    laps["driver"] = laps["code"].fillna(laps["driverRef"].str[:3].str.upper()).astype(str)
    laps["driverRef"] = laps["driverRef"].astype(str)
    laps["constructor"] = laps["constructor_name"].fillna(laps["constructorRef"]).astype(str)
    laps["constructorRef"] = laps["constructorRef"].astype(str)
    laps["reg_era"] = laps["season"].map(_assign_reg_era)
    laps["position"] = pd.to_numeric(laps["position"], errors="coerce").fillna(10).astype(int)
    laps["quali_pace_delta"] = laps["quali_pace_delta"].fillna(laps.groupby("race_weekend_id")["quali_pace_delta"].transform("median")).fillna(1.2)
    laps["quali_upgrade_delta_lagged"] = laps["quali_upgrade_delta_lagged"].fillna(0.0)

    keep_cols = [
        "race_weekend_id",
        "season",
        "round_number",
        "reg_era",
        "circuit",
        "driver",
        "driverRef",
        "constructor",
        "constructorRef",
        "lap_number",
        "total_laps",
        "position",
        "lap_time_sec",
        "compound",
        "stint_number",
        "tyre_age",
        "is_pit_in_lap",
        "is_pit_out_lap",
        "safety_car",
        "vsc",
        "red_flag",
        "gap_ahead",
        "pole_quali_sec",
        "quali_pace_delta",
        "quali_upgrade_delta_lagged",
        "track_temp",
        "air_temp",
        "humidity",
        "rainfall",
    ]
    out_df = laps[keep_cols].reset_index(drop=True)

    # Extract latest season (2026) real standings & 2025 standings using constructorRef/driverRef
    standings_by_year: dict[str, list[dict[str, Any]]] = {}
    for target_yr in (2025, 2026):
        yr_races = races[races["year"] == target_yr].sort_values("round")
        if yr_races.empty:
            continue
        last_race_id = int(yr_races.iloc[-1]["raceId"])
        cs_yr = (
            constructor_standings[constructor_standings["raceId"] == last_race_id]
            .merge(constructors[["constructorId", "constructorRef", "name"]], on="constructorId", how="left")
            .sort_values("position")
        )
        # Attach constructor_results total points verification + primary drivers from driver_standings/results
        yr_res = res[res["year"] == target_yr]
        yr_ds = (
            driver_standings[driver_standings["raceId"] == last_race_id]
            .merge(drivers[["driverId", "driverRef", "code"]], on="driverId", how="left")
        )
        ds_pts = dict(zip(yr_ds["driverRef"], yr_ds["points"]))

        cr_sum = (
            constructor_results[constructor_results["raceId"].isin(set(yr_races["raceId"]))]
            .merge(constructors[["constructorId", "constructorRef"]], on="constructorId", how="left")
            .groupby("constructorRef")["points"]
            .sum()
            .to_dict()
        )
        # Constructor median qualifying pace offset & upgrade delta for that season
        yr_perf = team_perf[team_perf["year"] == target_yr]
        pace_by_ref = yr_perf.groupby("constructorRef")["team_quali_offset"].median().to_dict()
        upg_by_ref = yr_perf.groupby("constructorRef")["quali_upgrade_delta_lagged"].last().to_dict()

        rows_st: list[dict[str, Any]] = []
        for _, row in cs_yr.iterrows():
            cref = str(row["constructorRef"])
            team_drvs = (
                yr_res[yr_res["constructorRef"] == cref]
                .groupby(["driverRef", "driver_code"], as_index=False)
                .size()
                .sort_values("size", ascending=False)
            )
            top_codes = [str(c) for c in team_drvs["driver_code"].head(2).tolist()]
            top_refs = [str(r_ref) for r_ref in team_drvs["driverRef"].head(2).tolist()]
            rows_st.append(
                {
                    "position": int(row["position"]),
                    "constructorRef": cref,
                    "constructor": str(row["name"]),
                    "points": float(row["points"]),
                    "constructor_results_points": float(cr_sum.get(cref, row["points"])),
                    "wins": int(row["wins"]),
                    "drivers": top_codes if top_codes else ["DRV1", "DRV2"],
                    "driver_refs": top_refs,
                    "driver_points": {r_ref: float(ds_pts.get(r_ref, 0.0)) for r_ref in top_refs},
                    "base_pace_offset": round(float(pace_by_ref.get(cref, 0.25)), 3),
                    "upgrade_pace_delta": round(float(upg_by_ref.get(cref, -0.05)), 3),
                    "mechanical_dnf_rate": float(mech_dnf_by_constructor.get(cref, 0.055)),
                }
            )
        standings_by_year[str(target_yr)] = rows_st

    # Map real circuit pit loss & SC rates to both circuitRef and short keys
    pit_loss_enriched = dict(real_circuit_pit_loss)
    sc_rate_enriched = dict(real_circuit_sc_rate)
    for cref, short_key in CIRCUIT_REF_TO_SHORT.items():
        if cref in real_circuit_pit_loss:
            pit_loss_enriched[short_key] = real_circuit_pit_loss[cref]
        if cref in real_circuit_sc_rate:
            sc_rate_enriched[short_key] = real_circuit_sc_rate[cref]

    metadata: dict[str, Any] = {
        "data_source": "kaggle_1950_2026_plus_race_events",
        "min_year": min_year,
        "max_year": max_year,
        "total_races": int(out_df["race_weekend_id"].nunique()),
        "total_laps": int(len(out_df)),
        "sc_laps_tagged": int(out_df["safety_car"].sum()),
        "vsc_laps_tagged": int(out_df["vsc"].sum()),
        "red_flag_laps_tagged": int(out_df["red_flag"].sum()),
        "circuit_pit_loss_sec": pit_loss_enriched,
        "circuit_sc_rate": sc_rate_enriched,
        "constructor_mechanical_dnf_rate": mech_dnf_by_constructor,
        "standings_by_year": standings_by_year,
    }
    return out_df, metadata
