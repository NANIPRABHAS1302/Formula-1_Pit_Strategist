from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CircuitSpec:
    key: str
    name: str
    country: str
    total_laps: int
    base_lap_sec: float
    pit_loss_sec: float
    is_street: bool
    tyre_stress: float
    sc_base_rate: float
    overtaking_difficulty: float
    default_track_temp: float


CIRCUITS: dict[str, CircuitSpec] = {
    "bahrain": CircuitSpec("bahrain", "Bahrain Grand Prix", "Bahrain", 57, 94.2, 22.8, False, 1.25, 0.28, 0.35, 31.0),
    "jeddah": CircuitSpec("jeddah", "Saudi Arabian Grand Prix", "Saudi Arabia", 50, 91.4, 20.5, True, 0.85, 0.68, 0.55, 33.0),
    "melbourne": CircuitSpec("melbourne", "Australian Grand Prix", "Australia", 58, 80.5, 19.6, True, 0.95, 0.58, 0.60, 29.0),
    "suzuka": CircuitSpec("suzuka", "Japanese Grand Prix", "Japan", 53, 93.1, 22.2, False, 1.32, 0.35, 0.65, 28.0),
    "miami": CircuitSpec("miami", "Miami Grand Prix", "USA", 57, 90.8, 21.0, True, 1.00, 0.52, 0.50, 42.0),
    "monaco": CircuitSpec("monaco", "Monaco Grand Prix", "Monaco", 78, 74.6, 19.2, True, 0.65, 0.78, 0.96, 36.0),
    "barcelona": CircuitSpec("barcelona", "Spanish Grand Prix", "Spain", 66, 77.8, 22.4, False, 1.30, 0.26, 0.58, 39.0),
    "silverstone": CircuitSpec("silverstone", "British Grand Prix", "UK", 52, 89.2, 20.8, False, 1.28, 0.45, 0.40, 27.0),
    "spa": CircuitSpec("spa", "Belgian Grand Prix", "Belgium", 44, 106.8, 21.6, False, 1.15, 0.50, 0.32, 24.0),
    "monza": CircuitSpec("monza", "Italian Grand Prix", "Italy", 53, 82.4, 24.1, False, 0.82, 0.36, 0.30, 38.0),
    "baku": CircuitSpec("baku", "Azerbaijan Grand Prix", "Azerbaijan", 51, 104.2, 20.9, True, 0.88, 0.74, 0.45, 34.0),
    "singapore": CircuitSpec("singapore", "Singapore Grand Prix", "Singapore", 62, 96.5, 28.2, True, 1.05, 0.82, 0.82, 35.0),
    "austin": CircuitSpec("austin", "United States Grand Prix", "USA", 56, 97.4, 21.4, False, 1.22, 0.38, 0.42, 37.0),
    "interlagos": CircuitSpec("interlagos", "Sao Paulo Grand Prix", "Brazil", 71, 72.8, 21.1, False, 1.12, 0.62, 0.38, 30.0),
    "las_vegas": CircuitSpec("las_vegas", "Las Vegas Grand Prix", "USA", 50, 95.3, 21.5, True, 0.78, 0.56, 0.36, 17.0),
    "abu_dhabi": CircuitSpec("abu_dhabi", "Abu Dhabi Grand Prix", "UAE", 58, 87.9, 21.8, False, 1.02, 0.30, 0.52, 32.0),
}

CONSTRUCTORS_GRID: list[dict[str, object]] = [
    {"constructor": "McLaren", "drivers": ["NOR", "PIA"], "base_offset": -0.42, "upgrade_slope": -0.024, "deg_mult": 0.93},
    {"constructor": "Ferrari", "drivers": ["LEC", "HAM"], "base_offset": -0.34, "upgrade_slope": -0.016, "deg_mult": 0.96},
    {"constructor": "Red Bull", "drivers": ["VER", "LAW"], "base_offset": -0.38, "upgrade_slope": -0.010, "deg_mult": 0.95},
    {"constructor": "Mercedes", "drivers": ["RUS", "ANT"], "base_offset": -0.22, "upgrade_slope": -0.018, "deg_mult": 0.98},
    {"constructor": "Aston Martin", "drivers": ["ALO", "STR"], "base_offset": 0.26, "upgrade_slope": -0.008, "deg_mult": 1.04},
    {"constructor": "Alpine", "drivers": ["GAS", "DOO"], "base_offset": 0.42, "upgrade_slope": -0.012, "deg_mult": 1.05},
    {"constructor": "Williams", "drivers": ["ALB", "SAI"], "base_offset": 0.35, "upgrade_slope": -0.015, "deg_mult": 1.02},
    {"constructor": "Racing Bulls", "drivers": ["TSU", "HAD"], "base_offset": 0.48, "upgrade_slope": -0.009, "deg_mult": 1.03},
    {"constructor": "Haas", "drivers": ["OCO", "BEA"], "base_offset": 0.55, "upgrade_slope": -0.011, "deg_mult": 1.07},
    {"constructor": "Sauber", "drivers": ["HUL", "BOR"], "base_offset": 0.78, "upgrade_slope": -0.006, "deg_mult": 1.09},
]

COMPOUND_PHYSICS: dict[str, dict[str, float]] = {
    "SOFT": {"pace_delta": -0.78, "deg_linear": 0.088, "deg_quad": 0.0024, "cliff_lap": 17.0},
    "MEDIUM": {"pace_delta": -0.22, "deg_linear": 0.052, "deg_quad": 0.0011, "cliff_lap": 27.0},
    "HARD": {"pace_delta": 0.28, "deg_linear": 0.030, "deg_quad": 0.0005, "cliff_lap": 39.0},
    "INTERMEDIATE": {"pace_delta": 5.40, "deg_linear": 0.060, "deg_quad": 0.0015, "cliff_lap": 26.0},
    "WET": {"pace_delta": 10.20, "deg_linear": 0.045, "deg_quad": 0.0010, "cliff_lap": 32.0},
}

SEASON_PACE_SHIFT: dict[int, dict[str, float]] = {
    2023: {"Red Bull": -0.35, "McLaren": 0.25, "Ferrari": 0.08, "Mercedes": 0.05, "Aston Martin": -0.15},
    2024: {"Red Bull": -0.10, "McLaren": -0.12, "Ferrari": -0.05, "Mercedes": 0.02, "Aston Martin": 0.12},
    2025: {"Red Bull": 0.04, "McLaren": -0.22, "Ferrari": -0.10, "Mercedes": -0.06, "Williams": -0.10},
}


def generate_synthetic_f1_dataset(
    seasons: list[int] | None = None,
    circuits_per_season: int = 12,
    drivers_per_race: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate physics-consistent multi-season F1 lap telemetry dataset."""
    rng = np.random.default_rng(seed)
    seasons = seasons or [2023, 2024, 2025]
    circuit_keys = list(CIRCUITS.keys())[:circuits_per_season]

    records: list[dict[str, object]] = []

    driver_roster: list[tuple[str, str, float, float, float, float]] = []
    # Interleave lead drivers across all 10 constructors first so compact subsets cover the full grid
    for idx in (0, 1):
        for team in CONSTRUCTORS_GRID:
            drv = team["drivers"][idx]  # type: ignore[index]
            driver_skill = -0.10 if idx == 0 else 0.09
            driver_roster.append(
                (
                    str(drv),
                    str(team["constructor"]),
                    float(team["base_offset"]),  # type: ignore[arg-type]
                    float(team["upgrade_slope"]),  # type: ignore[arg-type]
                    float(team["deg_mult"]),  # type: ignore[arg-type]
                    driver_skill,
                )
            )
    selected_drivers = driver_roster[:drivers_per_race]

    for season in seasons:
        season_shift = SEASON_PACE_SHIFT.get(season, {})
        for round_idx, ckey in enumerate(circuit_keys, start=1):
            spec = CIRCUITS[ckey]
            race_id = f"{season}_R{round_idx:02d}_{ckey}"
            total_laps = spec.total_laps

            # Race weather conditions
            track_temp = float(np.clip(spec.default_track_temp + rng.normal(0.0, 3.8), 14.0, 52.0))
            air_temp = float(np.clip(track_temp - rng.uniform(5.0, 12.0), 10.0, 38.0))
            humidity = float(np.clip(rng.normal(52.0, 14.0), 18.0, 92.0))
            is_wet_race = rng.random() < (0.24 if ckey in {"silverstone", "spa", "interlagos", "suzuka"} else 0.08)
            rain_start = int(rng.integers(max(8, total_laps // 4), max(12, int(total_laps * 0.65)))) if is_wet_race else 999
            rain_end = min(total_laps, rain_start + int(rng.integers(10, 22))) if is_wet_race else 999

            # Safety Car & VSC schedule (higher on street circuits or wet races)
            sc_prob = min(0.92, spec.sc_base_rate + (0.22 if is_wet_race else 0.0))
            sc_laps: set[int] = set()
            vsc_laps: set[int] = set()
            if rng.random() < sc_prob:
                sc_start = int(rng.integers(4, max(6, total_laps - 8)))
                sc_len = int(rng.integers(3, 6))
                sc_laps.update(range(sc_start, min(total_laps, sc_start + sc_len)))
            if rng.random() < (0.35 if spec.is_street else 0.22):
                vsc_start = int(rng.integers(8, max(10, total_laps - 5)))
                if vsc_start not in sc_laps:
                    vsc_laps.update([vsc_start, min(total_laps, vsc_start + 1)])

            # Simulate drivers in parallel for realistic lap-by-lap positions and gaps
            driver_states = []
            for d_idx, (drv, team_name, base_off, upg_slope, deg_mult, skill) in enumerate(selected_drivers):
                # Choose realistic 1-stop or 2-stop strategy
                two_stop = spec.tyre_stress >= 1.15 or rng.random() < 0.42
                if two_stop:
                    p1 = int(np.clip(round(total_laps * rng.uniform(0.26, 0.34)), 10, total_laps - 18))
                    p2 = int(np.clip(round(total_laps * rng.uniform(0.60, 0.70)), p1 + 10, total_laps - 8))
                    plan = [(1, "SOFT" if rng.random() < 0.55 else "MEDIUM"), (p1, "MEDIUM"), (p2, "HARD" if rng.random() < 0.6 else "MEDIUM")]
                else:
                    p1 = int(np.clip(round(total_laps * rng.uniform(0.36, 0.50)), 12, total_laps - 12))
                    start_c = "MEDIUM" if rng.random() < 0.75 else "SOFT"
                    plan = [(1, start_c), (p1, "HARD")]

                team_round_offset = (
                    base_off
                    + season_shift.get(team_name, 0.0)
                    + upg_slope * (round_idx - 1)
                    + float(rng.normal(0.0, 0.05))
                )
                driver_states.append(
                    {
                        "driver": drv,
                        "constructor": team_name,
                        "pace_offset": team_round_offset + skill,
                        "deg_mult": deg_mult,
                        "plan": plan,
                        "cum_time": d_idx * 0.45,
                        "compound": plan[0][1],
                        "stint_number": 1,
                        "tyre_age": 0,
                        "next_stop_idx": 1,
                    }
                )

            for lap in range(1, total_laps + 1):
                is_sc = int(lap in sc_laps)
                is_vsc = int(lap in vsc_laps)
                rainfall = 1.0 if (rain_start <= lap <= rain_end) else 0.0
                lap_track_temp = track_temp - (4.5 if rainfall > 0 else 0.0) + float(rng.normal(0.0, 0.35))

                # Sort by cumulative race time before the lap to compute grid/position & gap_ahead
                order = sorted(range(len(driver_states)), key=lambda i: driver_states[i]["cum_time"])
                pos_map = {idx: pos + 1 for pos, idx in enumerate(order)}
                gap_map: dict[int, float] = {}
                for pos, idx in enumerate(order):
                    if pos == 0:
                        gap_map[idx] = 8.0
                    else:
                        prev_idx = order[pos - 1]
                        gap_map[idx] = float(
                            np.clip(driver_states[idx]["cum_time"] - driver_states[prev_idx]["cum_time"], 0.15, 25.0)
                        )

                for idx, st in enumerate(driver_states):
                    is_pit_in = False
                    is_pit_out = False

                    # Check scheduled pit or rain crossover pit
                    if rainfall > 0 and st["compound"] in {"SOFT", "MEDIUM", "HARD"} and lap > 2:
                        is_pit_in = True
                        next_comp = "INTERMEDIATE"
                    elif rainfall == 0 and st["compound"] in {"INTERMEDIATE", "WET"} and lap > rain_end:
                        is_pit_in = True
                        next_comp = "MEDIUM"
                    elif st["next_stop_idx"] < len(st["plan"]) and lap == st["plan"][st["next_stop_idx"]][0]:
                        is_pit_in = True
                        next_comp = st["plan"][st["next_stop_idx"]][1]
                        st["next_stop_idx"] += 1
                    else:
                        next_comp = st["compound"]

                    if st["tyre_age"] == 0 and lap > 1:
                        is_pit_out = True

                    st["tyre_age"] += 1
                    comp = str(st["compound"])
                    cphys = COMPOUND_PHYSICS[comp]

                    fuel_remaining_frac = (total_laps - lap) / max(total_laps, 1)
                    fuel_penalty = fuel_remaining_frac * total_laps * 0.032

                    age = float(st["tyre_age"])
                    cliff_excess = max(0.0, age - cphys["cliff_lap"])
                    deg_penalty = (
                        (cphys["deg_linear"] * age + cphys["deg_quad"] * (age**2) + 0.18 * (cliff_excess**1.4))
                        * spec.tyre_stress
                        * float(st["deg_mult"])
                        * (1.0 + 0.008 * (lap_track_temp - 30.0))
                    )

                    gap_ahead = gap_map[idx]
                    dirty_air_penalty = (0.38 * (1.2 - gap_ahead) * (0.6 + 0.6 * spec.overtaking_difficulty)) if gap_ahead < 1.2 else 0.0

                    weather_penalty = 0.0
                    if rainfall > 0 and comp in {"SOFT", "MEDIUM", "HARD"}:
                        weather_penalty = 11.5
                    elif rainfall == 0 and comp == "INTERMEDIATE":
                        weather_penalty = 4.2

                    lap_time = (
                        spec.base_lap_sec
                        + float(st["pace_offset"])
                        + cphys["pace_delta"]
                        + fuel_penalty
                        + deg_penalty
                        + dirty_air_penalty
                        + weather_penalty
                        + (0.015 * (lap_track_temp - 30.0))
                        + float(rng.normal(0.0, 0.22))
                    )

                    if lap == 1:
                        lap_time += 4.2 + pos_map[idx] * 0.22
                    if is_pit_in:
                        lap_time += spec.pit_loss_sec * 0.62
                    if is_pit_out:
                        lap_time += spec.pit_loss_sec * 0.38
                    if is_sc:
                        lap_time = spec.base_lap_sec * 1.34 + float(rng.normal(0.0, 0.6))
                    elif is_vsc:
                        lap_time = spec.base_lap_sec * 1.22 + float(rng.normal(0.0, 0.4))

                    st["cum_time"] += lap_time

                    records.append(
                        {
                            "race_weekend_id": race_id,
                            "season": season,
                            "round_number": round_idx,
                            "circuit": ckey,
                            "driver": st["driver"],
                            "constructor": st["constructor"],
                            "lap_number": lap,
                            "total_laps": total_laps,
                            "position": pos_map[idx],
                            "lap_time_sec": round(float(lap_time), 4),
                            "compound": comp,
                            "stint_number": int(st["stint_number"]),
                            "tyre_age": int(st["tyre_age"]),
                            "is_pit_in_lap": bool(is_pit_in),
                            "is_pit_out_lap": bool(is_pit_out),
                            "safety_car": is_sc,
                            "vsc": is_vsc,
                            "gap_ahead": round(gap_ahead, 3),
                            "track_temp": round(lap_track_temp, 2),
                            "air_temp": round(air_temp, 2),
                            "humidity": round(humidity, 1),
                            "rainfall": rainfall,
                        }
                    )

                    if is_pit_in:
                        st["compound"] = next_comp
                        st["stint_number"] = int(st["stint_number"]) + 1
                        st["tyre_age"] = 0

    return pd.DataFrame(records)


def generate_compact_sample(seed: int = 42) -> pd.DataFrame:
    """Generate a compact 3-season sample fixture spanning all 10 constructors for fast CI and tests."""
    return generate_synthetic_f1_dataset(
        seasons=[2023, 2024, 2025],
        circuits_per_season=5,
        drivers_per_race=10,
        seed=seed,
    )
