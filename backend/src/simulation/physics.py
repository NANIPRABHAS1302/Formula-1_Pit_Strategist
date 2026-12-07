from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.data.sample_generator import CIRCUITS, COMPOUND_PHYSICS, CircuitSpec

ROOT_DIR = Path(__file__).resolve().parents[3]
REAL_TELEMETRY_PATH = ROOT_DIR / "data" / "sample" / "real_circuit_telemetry.json"

DRY_COMPOUNDS: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD")
ALL_COMPOUNDS: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")

CIRCUIT_ALIASES: dict[str, str] = {
    "albert_park": "melbourne",
    "americas": "austin",
    "catalunya": "barcelona",
    "marina_bay": "singapore",
    "vegas": "las_vegas",
    "yas_marina": "abu_dhabi",
}


@dataclass(frozen=True)
class RegEraParams:
    name: str
    fuel_burn_sec_per_lap: float
    dirty_air_mult: float
    pace_offset_sec: float
    mgu_k_harvest_deg_mult: float


REG_ERA_MAP: dict[str, RegEraParams] = {
    "2018-2021": RegEraParams(
        name="2018-2021",
        fuel_burn_sec_per_lap=0.034,
        dirty_air_mult=1.22,
        pace_offset_sec=-0.65,
        mgu_k_harvest_deg_mult=1.02,
    ),
    "2022-2025": RegEraParams(
        name="2022-2025",
        fuel_burn_sec_per_lap=0.032,
        dirty_air_mult=1.00,
        pace_offset_sec=0.0,
        mgu_k_harvest_deg_mult=1.00,
    ),
    "2026": RegEraParams(
        name="2026",
        fuel_burn_sec_per_lap=0.028,
        dirty_air_mult=0.82,
        pace_offset_sec=-0.45,
        mgu_k_harvest_deg_mult=1.05,
    ),
}


@lru_cache(maxsize=1)
def load_real_telemetry_priors() -> dict[str, Any]:
    """Load real Kaggle-derived circuit pit-lane loss times and SC rates if available."""
    if REAL_TELEMETRY_PATH.exists():
        try:
            return json.loads(REAL_TELEMETRY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def get_circuit_spec(circuit: str) -> CircuitSpec:
    raw_key = circuit.lower().strip()
    key = CIRCUIT_ALIASES.get(raw_key, raw_key)
    spec = CIRCUITS.get(key, CIRCUITS["bahrain"])

    priors = load_real_telemetry_priors()
    pit_map = priors.get("circuit_pit_loss_sec", {})
    sc_map = priors.get("circuit_sc_rate", {})

    real_pit = pit_map.get(raw_key) or pit_map.get(key)
    real_sc = sc_map.get(raw_key) or sc_map.get(key)
    updates: dict[str, Any] = {}
    if real_pit is not None and 14.0 <= float(real_pit) <= 38.0:
        updates["pit_loss_sec"] = round(float(real_pit), 2)
    if real_sc is not None and 0.05 <= float(real_sc) <= 0.98:
        updates["sc_base_rate"] = round(float(real_sc), 3)
    return replace(spec, **updates) if updates else spec


def get_all_circuit_specs() -> list[CircuitSpec]:
    return [get_circuit_spec(k) for k in CIRCUITS]


def get_reg_era(reg_era: str) -> RegEraParams:
    return REG_ERA_MAP.get(reg_era, REG_ERA_MAP["2022-2025"])


def compute_pit_loss(
    circuit: CircuitSpec,
    safety_car: bool = False,
    vsc: bool = False,
    pit_crew_delta_sec: float = 0.0,
) -> float:
    """Compute effective pit-lane time loss under green, VSC, or full Safety Car."""
    base_loss = circuit.pit_loss_sec + pit_crew_delta_sec
    if safety_car:
        return round(base_loss * 0.54, 3)
    if vsc:
        return round(base_loss * 0.64, 3)
    return round(base_loss, 3)


def compute_dirty_air_penalty(
    gap_ahead_sec: float,
    overtaking_difficulty: float,
    reg_era: str = "2022-2025",
) -> float:
    """Aerodynamic wake loss when following within 1.2s of car ahead."""
    if gap_ahead_sec >= 1.2:
        return 0.0
    era = get_reg_era(reg_era)
    proximity = max(0.0, 1.2 - gap_ahead_sec)
    return float(0.42 * proximity * (0.65 + 0.65 * overtaking_difficulty) * era.dirty_air_mult)


def compute_weather_crossover_penalty(compound: str, rainfall: float) -> float:
    """Dry-to-Inter/Wet crossover penalty based on surface moisture (0.0 dry -> 1.0 wet)."""
    comp = compound.upper()
    rain = max(0.0, min(1.0, float(rainfall)))
    if rain < 0.15:
        if comp in DRY_COMPOUNDS:
            return 0.0
        if comp == "INTERMEDIATE":
            return 4.6
        return 9.2
    if rain < 0.65:
        if comp == "INTERMEDIATE":
            return 0.0
        if comp == "WET":
            return 2.8
        return 7.5 + 8.0 * rain
    if comp == "WET":
        return 0.0
    if comp == "INTERMEDIATE":
        return 2.4
    return 14.5 + 5.0 * rain


def has_satisfied_two_compound_rule(compounds_used: set[str], wet_race: bool = False) -> bool:
    """FIA Sporting Regulation: must use >= 2 distinct dry slick compounds in a dry race."""
    if wet_race:
        return True
    dry_used = {c.upper() for c in compounds_used if c.upper() in DRY_COMPOUNDS}
    return len(dry_used) >= 2


def compute_lap_time_physics(
    circuit: CircuitSpec,
    lap_number: int,
    compound: str,
    tyre_age: int,
    track_temp: float = 32.0,
    rainfall: float = 0.0,
    gap_ahead: float = 2.5,
    safety_car: bool = False,
    vsc: bool = False,
    constructor_pace_offset: float = 0.0,
    reg_era: str = "2022-2025",
    noise_sec: float = 0.0,
) -> float:
    """Deterministic single-lap physics model shared by F1RaceEnv, DP solver, and baselines."""
    if safety_car:
        return circuit.base_lap_sec * 1.34 + noise_sec
    if vsc:
        return circuit.base_lap_sec * 1.22 + noise_sec

    comp = compound.upper()
    cphys = COMPOUND_PHYSICS.get(comp, COMPOUND_PHYSICS["MEDIUM"])
    era = get_reg_era(reg_era)

    fuel_remaining_laps = max(0, circuit.total_laps - lap_number)
    fuel_penalty = fuel_remaining_laps * era.fuel_burn_sec_per_lap

    age = float(max(1, tyre_age))
    cliff_excess = max(0.0, age - cphys["cliff_lap"])
    temp_mult = 1.0 + 0.008 * (track_temp - 30.0)
    deg_penalty = (
        (cphys["deg_linear"] * age + cphys["deg_quad"] * (age**2) + 0.19 * (cliff_excess**1.42))
        * circuit.tyre_stress
        * temp_mult
        * era.mgu_k_harvest_deg_mult
    )

    dirty_air = compute_dirty_air_penalty(gap_ahead, circuit.overtaking_difficulty, reg_era=reg_era)
    weather_pen = compute_weather_crossover_penalty(comp, rainfall)

    lap_time = (
        circuit.base_lap_sec
        + constructor_pace_offset
        + era.pace_offset_sec
        + cphys["pace_delta"]
        + fuel_penalty
        + deg_penalty
        + dirty_air
        + weather_pen
        + 0.014 * (track_temp - 30.0)
        + noise_sec
    )
    if lap_number == 1:
        lap_time += 4.2
    return float(lap_time)
