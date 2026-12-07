from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.data.jolpica_loader import JolpicaClient

F1_RACE_POINTS: list[int] = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]


@dataclass
class ConstructorProfile:
    constructor: str
    chassis: str
    power_unit: str
    works_or_customer: str
    engine_supplier: str
    team_color: str
    drivers: list[str]
    current_points: float
    wins: int
    base_pace_offset: float
    reliability_dnf_rate: float
    avg_pit_stop_sec: float
    upgrade_pace_delta: float
    fia_aero_atr_pct: int


DEFAULT_CONSTRUCTORS: list[ConstructorProfile] = [
    ConstructorProfile("McLaren", "MCL39", "Mercedes-AMG M16", "Customer", "Mercedes", "#FF8000", ["NOR", "PIA"], 412.0, 7, -0.44, 0.035, 2.38, -0.14, 70),
    ConstructorProfile("Ferrari", "SF-25", "Ferrari 066/12", "Works", "Ferrari", "#E8002D", ["LEC", "HAM"], 368.0, 5, -0.35, 0.045, 2.49, -0.09, 75),
    ConstructorProfile("Red Bull", "RB21", "Honda RBPT H002", "Works", "Honda RBPT", "#3671C6", ["VER", "LAW"], 354.0, 5, -0.34, 0.048, 2.31, -0.05, 80),
    ConstructorProfile("Mercedes", "W16", "Mercedes-AMG M16", "Works", "Mercedes", "#27F4D2", ["RUS", "ANT"], 298.0, 3, -0.22, 0.042, 2.55, -0.11, 85),
    ConstructorProfile("Williams", "FW47", "Mercedes-AMG M16", "Customer", "Mercedes", "#64C4FF", ["ALB", "SAI"], 114.0, 0, 0.24, 0.068, 2.74, -0.12, 90),
    ConstructorProfile("Aston Martin", "AMR25", "Mercedes-AMG M16", "Customer", "Mercedes", "#229971", ["ALO", "STR"], 96.0, 0, 0.30, 0.062, 2.66, -0.04, 95),
    ConstructorProfile("Alpine", "A525", "Renault E-Tech RE25", "Works", "Renault", "#FF87BC", ["GAS", "DOO"], 74.0, 0, 0.41, 0.075, 2.82, -0.08, 100),
    ConstructorProfile("Racing Bulls", "VCARB 02", "Honda RBPT H002", "Customer", "Honda RBPT", "#6692FF", ["TSU", "HAD"], 68.0, 0, 0.45, 0.064, 2.62, -0.06, 105),
    ConstructorProfile("Haas", "VF-25", "Ferrari 066/12", "Customer", "Ferrari", "#B6BABD", ["OCO", "BEA"], 56.0, 0, 0.52, 0.072, 2.88, -0.07, 110),
    ConstructorProfile("Sauber", "C45", "Ferrari 066/12", "Customer", "Ferrari", "#52E252", ["HUL", "BOR"], 28.0, 0, 0.74, 0.082, 3.05, -0.05, 115),
]

REG_2026_SHIFTS: dict[str, dict[str, Any]] = {
    "McLaren": {"pace_shift": 0.04, "power_unit": "Mercedes-AMG 2026", "works_or_customer": "Customer"},
    "Ferrari": {"pace_shift": -0.06, "power_unit": "Ferrari 2026 PU", "works_or_customer": "Works"},
    "Red Bull": {"pace_shift": 0.14, "power_unit": "Red Bull Ford Powertrains", "works_or_customer": "Works"},
    "Mercedes": {"pace_shift": -0.18, "power_unit": "Mercedes-AMG 2026", "works_or_customer": "Works"},
    "Aston Martin": {"pace_shift": -0.22, "power_unit": "Honda 2026 Works", "works_or_customer": "Works"},
    "Williams": {"pace_shift": -0.08, "power_unit": "Mercedes-AMG 2026", "works_or_customer": "Customer"},
    "Alpine": {"pace_shift": -0.05, "power_unit": "Mercedes-AMG 2026", "works_or_customer": "Customer"},
    "Racing Bulls": {"pace_shift": 0.10, "power_unit": "Red Bull Ford Powertrains", "works_or_customer": "Customer"},
    "Haas": {"pace_shift": 0.02, "power_unit": "Ferrari 2026 PU", "works_or_customer": "Customer"},
    "Sauber": {"pace_shift": -0.18, "power_unit": "Audi 2026 Works PU", "works_or_customer": "Works"},
}


def get_constructors_standings(season: int = 2025, try_live: bool = False) -> list[dict[str, Any]]:
    """Return enriched constructor standings (with optional live Jolpica-F1 point overlay)."""
    profiles = [asdict(c) for c in DEFAULT_CONSTRUCTORS]

    if try_live:
        try:
            with JolpicaClient(timeout=6.0, max_retries=1) as client:
                live_df = client.get_constructor_standings(season=season)
            if not live_df.empty:
                live_map = {str(r["constructor"]).lower(): (float(r["points"]), int(r["wins"])) for _, r in live_df.iterrows()}
                for p in profiles:
                    key = p["constructor"].lower()
                    for lk, (pts, wins) in live_map.items():
                        if key in lk or lk in key:
                            p["current_points"] = pts
                            p["wins"] = wins
                            break
        except Exception:
            pass

    if season >= 2026:
        for p in profiles:
            shift = REG_2026_SHIFTS.get(p["constructor"], {})
            p["power_unit"] = shift.get("power_unit", p["power_unit"])
            p["works_or_customer"] = shift.get("works_or_customer", p["works_or_customer"])
            p["base_pace_offset"] = round(float(p["base_pace_offset"]) + float(shift.get("pace_shift", 0.0)), 3)

    profiles.sort(key=lambda x: (-x["current_points"], x["base_pace_offset"]))
    for rank, p in enumerate(profiles, start=1):
        p["position"] = rank
    return profiles


def simulate_championship_monte_carlo(
    n_sims: int = 600,
    remaining_races: int = 10,
    reg_era: str = "2022-2025",
    upgrade_intensity: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Monte Carlo projection of Constructors' & Drivers' Championship standings."""
    rng = np.random.default_rng(seed)
    season = 2026 if reg_era == "2026" else 2025
    standings = get_constructors_standings(season=season, try_live=False)
    n_teams = len(standings)

    team_points_sims = np.zeros((n_sims, n_teams), dtype=np.float64)
    team_wins_sims = np.zeros((n_sims, n_teams), dtype=np.int32)
    driver_entries: list[tuple[str, str, int, float]] = []
    for t_idx, team in enumerate(standings):
        for d_idx, drv in enumerate(team["drivers"]):
            skill = -0.09 if d_idx == 0 else 0.08
            driver_entries.append((drv, team["constructor"], t_idx, skill))

    n_drivers = len(driver_entries)
    driver_points_sims = np.zeros((n_sims, n_drivers), dtype=np.float64)
    driver_pos_accum = np.zeros((n_sims, n_drivers), dtype=np.float64)

    base_pts = np.array([float(t["current_points"]) for t in standings])
    base_pace = np.array([float(t["base_pace_offset"]) for t in standings])
    dnf_rates = np.array([float(t["reliability_dnf_rate"]) for t in standings])
    pit_deltas = np.array([(float(t["avg_pit_stop_sec"]) - 2.55) * 0.12 for t in standings])
    atr_bonus = np.array([(float(t["fia_aero_atr_pct"]) - 85.0) * -0.0009 for t in standings])
    upgrade_slopes = np.array([float(t["upgrade_pace_delta"]) / 6.0 for t in standings]) * upgrade_intensity

    driver_team_idx = np.array([d[2] for d in driver_entries], dtype=np.int32)
    driver_skills = np.array([d[3] for d in driver_entries], dtype=np.float64)

    for sim in range(n_sims):
        t_pts = base_pts.copy() if reg_era != "2026" else np.zeros(n_teams, dtype=np.float64)
        t_wins = np.zeros(n_teams, dtype=np.int32)
        d_pts = np.zeros(n_drivers, dtype=np.float64)
        d_pos_sum = np.zeros(n_drivers, dtype=np.float64)

        for r in range(1, remaining_races + 1):
            # Evolving pace with FIA ATR aero allocation & in-season upgrades
            round_team_pace = (
                base_pace
                + pit_deltas
                + (upgrade_slopes + atr_bonus) * r
                + rng.normal(0.0, 0.14, size=n_teams)
            )
            driver_pace = round_team_pace[driver_team_idx] + driver_skills + rng.normal(0.0, 0.20, size=n_drivers)
            dnfs = rng.random(n_drivers) < dnf_rates[driver_team_idx]
            driver_pace = np.where(dnfs, 999.0 + rng.random(n_drivers), driver_pace)

            order = np.argsort(driver_pace)
            for finish_rank, d_idx in enumerate(order):
                d_pos_sum[d_idx] += finish_rank + 1
                if finish_rank < len(F1_RACE_POINTS) and not dnfs[d_idx]:
                    pts = F1_RACE_POINTS[finish_rank]
                    d_pts[d_idx] += pts
                    t_pts[driver_team_idx[d_idx]] += pts
                    if finish_rank == 0:
                        t_wins[driver_team_idx[d_idx]] += 1

        team_points_sims[sim] = t_pts
        team_wins_sims[sim] = t_wins
        driver_points_sims[sim] = d_pts
        driver_pos_accum[sim] = d_pos_sum / max(1, remaining_races)

    champ_winners = np.argmax(team_points_sims, axis=1)
    top3_counts = np.zeros(n_teams, dtype=np.int32)
    for sim in range(n_sims):
        top3 = np.argsort(-team_points_sims[sim])[:3]
        top3_counts[top3] += 1

    constructor_projections: list[dict[str, Any]] = []
    for idx, team in enumerate(standings):
        pts_arr = team_points_sims[:, idx]
        constructor_projections.append(
            {
                "constructor": team["constructor"],
                "team_color": team["team_color"],
                "chassis": team["chassis"],
                "power_unit": team["power_unit"],
                "works_or_customer": team["works_or_customer"],
                "fia_aero_atr_pct": team["fia_aero_atr_pct"],
                "current_points": float(team["current_points"]) if reg_era != "2026" else 0.0,
                "expected_final_points": round(float(np.mean(pts_arr)), 1),
                "p10_points": round(float(np.percentile(pts_arr, 10)), 1),
                "p50_points": round(float(np.percentile(pts_arr, 50)), 1),
                "p90_points": round(float(np.percentile(pts_arr, 90)), 1),
                "championship_win_prob": round(float(np.mean(champ_winners == idx)), 4),
                "top3_prob": round(float(top3_counts[idx] / n_sims), 4),
                "expected_additional_wins": round(float(np.mean(team_wins_sims[:, idx])), 2),
                "avg_pit_stop_sec": team["avg_pit_stop_sec"],
                "reliability_dnf_rate": team["reliability_dnf_rate"],
            }
        )
    constructor_projections.sort(key=lambda x: -x["expected_final_points"])

    driver_projections: list[dict[str, Any]] = []
    for d_idx, (drv, team_name, t_idx, _) in enumerate(driver_entries):
        driver_projections.append(
            {
                "driver": drv,
                "constructor": team_name,
                "team_color": standings[t_idx]["team_color"],
                "expected_points_remaining": round(float(np.mean(driver_points_sims[:, d_idx])), 1),
                "expected_avg_finish": round(float(np.mean(driver_pos_accum[:, d_idx])), 2),
                "podium_rate": round(float(np.mean(driver_pos_accum[:, d_idx] <= 3.5)), 3),
            }
        )
    driver_projections.sort(key=lambda x: -x["expected_points_remaining"])

    return {
        "reg_era": reg_era,
        "n_sims": n_sims,
        "remaining_races": remaining_races,
        "constructors": constructor_projections,
        "drivers": driver_projections,
    }


def get_development_trajectory(reg_era: str = "2022-2025") -> dict[str, Any]:
    """Return rolling 3-race in-season upgrade pace delta & FIA aero allocation curves."""
    season = 2026 if reg_era == "2026" else 2025
    standings = get_constructors_standings(season=season, try_live=False)
    rounds = [1, 4, 7, 10, 13, 16, 19, 22]

    trajectories: list[dict[str, Any]] = []
    for team in standings:
        base = float(team["base_pace_offset"])
        upg = float(team["upgrade_pace_delta"])
        atr = int(team["fia_aero_atr_pct"])
        atr_gain = (atr - 85) * -0.0022
        points_series = []
        for idx, rnd in enumerate(rounds):
            cumulative_delta = round(base + (upg / 4.0) * idx + atr_gain * idx, 3)
            rolling_3_delta = round((upg / 4.0) + atr_gain + (0.015 if idx % 3 == 0 else -0.01), 3)
            points_series.append(
                {
                    "round": rnd,
                    "pace_offset_sec": cumulative_delta,
                    "rolling_3race_upgrade_delta": rolling_3_delta,
                }
            )
        trajectories.append(
            {
                "constructor": team["constructor"],
                "team_color": team["team_color"],
                "chassis": team["chassis"],
                "power_unit": team["power_unit"],
                "works_or_customer": team["works_or_customer"],
                "fia_aero_atr_pct": atr,
                "season_upgrade_gain_sec": round(points_series[-1]["pace_offset_sec"] - points_series[0]["pace_offset_sec"], 3),
                "series": points_series,
            }
        )

    return {
        "reg_era": reg_era,
        "rounds": rounds,
        "teams": trajectories,
    }
