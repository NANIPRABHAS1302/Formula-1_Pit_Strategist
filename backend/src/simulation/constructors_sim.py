from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from src.data.jolpica_loader import JolpicaClient
from src.simulation.physics import load_real_telemetry_priors

F1_RACE_POINTS: list[int] = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]


@dataclass
class ConstructorProfile:
    constructorRef: str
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


CONSTRUCTORS_2025: list[ConstructorProfile] = [
    ConstructorProfile("mclaren", "McLaren", "MCL39", "Mercedes-AMG M16", "Customer", "Mercedes", "#FF8000", ["NOR", "PIA"], 412.0, 7, -0.44, 0.035, 2.38, -0.14, 70),
    ConstructorProfile("ferrari", "Ferrari", "SF-25", "Ferrari 066/12", "Works", "Ferrari", "#E8002D", ["LEC", "HAM"], 368.0, 5, -0.35, 0.045, 2.49, -0.09, 75),
    ConstructorProfile("red_bull", "Red Bull", "RB21", "Honda RBPT H002", "Works", "Honda RBPT", "#3671C6", ["VER", "TSU"], 354.0, 5, -0.34, 0.048, 2.31, -0.05, 80),
    ConstructorProfile("mercedes", "Mercedes", "W16", "Mercedes-AMG M16", "Works", "Mercedes", "#27F4D2", ["RUS", "ANT"], 298.0, 3, -0.22, 0.042, 2.55, -0.11, 85),
    ConstructorProfile("williams", "Williams", "FW47", "Mercedes-AMG M16", "Customer", "Mercedes", "#64C4FF", ["ALB", "SAI"], 114.0, 0, 0.24, 0.068, 2.74, -0.12, 90),
    ConstructorProfile("aston_martin", "Aston Martin", "AMR25", "Mercedes-AMG M16", "Customer", "Mercedes", "#229971", ["ALO", "STR"], 96.0, 0, 0.30, 0.062, 2.66, -0.04, 95),
    ConstructorProfile("alpine", "Alpine", "A525", "Renault E-Tech RE25", "Works", "Renault", "#FF87BC", ["GAS", "COL"], 74.0, 0, 0.41, 0.075, 2.82, -0.08, 100),
    ConstructorProfile("rb", "Racing Bulls", "VCARB 02", "Honda RBPT H002", "Customer", "Honda RBPT", "#6692FF", ["LAW", "HAD"], 68.0, 0, 0.45, 0.064, 2.62, -0.06, 105),
    ConstructorProfile("haas", "Haas", "VF-25", "Ferrari 066/12", "Customer", "Ferrari", "#B6BABD", ["OCO", "BEA"], 56.0, 0, 0.52, 0.072, 2.88, -0.07, 110),
    ConstructorProfile("sauber", "Kick Sauber", "C45", "Ferrari 066/12", "Customer", "Ferrari", "#52E252", ["HUL", "BOR"], 28.0, 0, 0.74, 0.082, 3.05, -0.05, 115),
]

# Official 2026 11-team grid including Audi (factory works) & Cadillac F1 Team
CONSTRUCTORS_2026: list[ConstructorProfile] = [
    ConstructorProfile("mercedes", "Mercedes", "W17", "Mercedes-AMG 2026 PU", "Works", "Mercedes", "#27F4D2", ["RUS", "ANT"], 652.0, 12, -0.52, 0.036, 2.48, -0.13, 70),
    ConstructorProfile("ferrari", "Ferrari", "SF-26", "Ferrari 2026 PU", "Works", "Ferrari", "#E8002D", ["LEC", "HAM"], 510.0, 2, -0.34, 0.044, 2.46, -0.10, 75),
    ConstructorProfile("red_bull", "Red Bull", "RB22", "Red Bull Ford Powertrains", "Works", "Red Bull Ford", "#3671C6", ["VER", "HAD"], 415.0, 3, -0.28, 0.052, 2.32, -0.08, 80),
    ConstructorProfile("mclaren", "McLaren", "MCL40", "Mercedes-AMG 2026 PU", "Customer", "Mercedes", "#FF8000", ["NOR", "PIA"], 398.0, 3, -0.30, 0.039, 2.39, -0.11, 85),
    ConstructorProfile("rb", "Racing Bulls", "VCARB 03", "Red Bull Ford Powertrains", "Customer", "Red Bull Ford", "#6692FF", ["LAW", "LIN"], 114.0, 0, 0.18, 0.062, 2.61, -0.09, 90),
    ConstructorProfile("alpine", "Alpine", "A526", "Mercedes-AMG 2026 PU", "Customer", "Mercedes", "#FF87BC", ["GAS", "COL"], 69.0, 0, 0.28, 0.068, 2.75, -0.08, 95),
    ConstructorProfile("haas", "Haas", "VF-26", "Ferrari 2026 PU", "Customer", "Ferrari", "#B6BABD", ["OCO", "BEA"], 31.0, 0, 0.42, 0.070, 2.84, -0.06, 100),
    ConstructorProfile("audi", "Audi", "R26", "Audi 2026 Works PU", "Works", "Audi", "#F50537", ["HUL", "BOR"], 28.0, 0, 0.46, 0.078, 2.92, -0.10, 105),
    ConstructorProfile("williams", "Williams", "FW48", "Mercedes-AMG 2026 PU", "Customer", "Mercedes", "#64C4FF", ["ALB", "SAI"], 12.0, 0, 0.54, 0.066, 2.72, -0.07, 110),
    ConstructorProfile("aston_martin", "Aston Martin", "AMR26", "Honda 2026 Works PU", "Works", "Honda", "#229971", ["ALO", "STR"], 7.0, 0, 0.58, 0.084, 2.68, -0.09, 115),
    ConstructorProfile("cadillac", "Cadillac", "MAC-26", "Ferrari 2026 PU", "Customer", "Ferrari", "#D4AF37", ["PER", "BOT"], 0.0, 0, 0.85, 0.092, 3.08, -0.08, 120),
]


def get_constructors_standings(season: int = 2026, try_live: bool = False) -> list[dict[str, Any]]:
    """Return enriched constructor standings overlaid with real Kaggle 2025/2026 metrics."""
    base_list = CONSTRUCTORS_2026 if season >= 2026 else CONSTRUCTORS_2025
    profiles = [asdict(c) for c in base_list]

    # Overlay real Kaggle standings, mechanical DNF rates, qualifying pace offsets & drivers
    priors = load_real_telemetry_priors()
    real_st_list = priors.get("standings_by_year", {}).get(str(season), [])
    real_by_ref = {str(r["constructorRef"]).lower(): r for r in real_st_list}
    mech_dnf_map = priors.get("constructor_mechanical_dnf_rate", {})

    for p in profiles:
        cref = str(p["constructorRef"]).lower()
        if cref in real_by_ref:
            rr = real_by_ref[cref]
            p["current_points"] = float(rr["points"])
            p["wins"] = int(rr["wins"])
            if rr.get("drivers"):
                p["drivers"] = list(rr["drivers"])[:2]
            if "base_pace_offset" in rr:
                p["base_pace_offset"] = round(float(rr["base_pace_offset"]), 3)
            if "upgrade_pace_delta" in rr:
                p["upgrade_pace_delta"] = round(float(rr["upgrade_pace_delta"]), 3)
        if cref in mech_dnf_map:
            p["reliability_dnf_rate"] = round(float(np.clip(mech_dnf_map[cref], 0.015, 0.25)), 4)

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

    profiles.sort(key=lambda x: (-x["current_points"], x["base_pace_offset"]))
    for rank, p in enumerate(profiles, start=1):
        p["position"] = rank
        p["fia_aero_atr_pct"] = 70 + (rank - 1) * 5
    return profiles


def simulate_championship_monte_carlo(
    n_sims: int = 600,
    remaining_races: int = 10,
    reg_era: str = "2026",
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
    atr_bonus = np.array([(float(t["fia_aero_atr_pct"]) - 90.0) * -0.0009 for t in standings])
    upgrade_slopes = np.array([float(t["upgrade_pace_delta"]) / 6.0 for t in standings]) * upgrade_intensity

    driver_team_idx = np.array([d[2] for d in driver_entries], dtype=np.int32)
    driver_skills = np.array([d[3] for d in driver_entries], dtype=np.float64)

    for sim in range(n_sims):
        t_pts = base_pts.copy()
        t_wins = np.zeros(n_teams, dtype=np.int32)
        d_pts = np.zeros(n_drivers, dtype=np.float64)
        d_pos_sum = np.zeros(n_drivers, dtype=np.float64)

        for r in range(1, remaining_races + 1):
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
                "constructorRef": team["constructorRef"],
                "constructor": team["constructor"],
                "team_color": team["team_color"],
                "chassis": team["chassis"],
                "power_unit": team["power_unit"],
                "works_or_customer": team["works_or_customer"],
                "fia_aero_atr_pct": team["fia_aero_atr_pct"],
                "current_points": float(team["current_points"]),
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
        "team_count": n_teams,
        "constructors": constructor_projections,
        "drivers": driver_projections,
    }


def get_development_trajectory(reg_era: str = "2026") -> dict[str, Any]:
    """Return rolling 3-race in-season upgrade pace delta & FIA aero allocation curves."""
    season = 2026 if reg_era == "2026" else 2025
    standings = get_constructors_standings(season=season, try_live=False)
    rounds = [1, 4, 7, 10, 13, 16, 19, 22]

    trajectories: list[dict[str, Any]] = []
    for team in standings:
        base = float(team["base_pace_offset"])
        upg = float(team["upgrade_pace_delta"])
        atr = int(team["fia_aero_atr_pct"])
        atr_gain = (atr - 90) * -0.0022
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
                "constructorRef": team["constructorRef"],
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
        "team_count": len(trajectories),
        "rounds": rounds,
        "teams": trajectories,
    }
