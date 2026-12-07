from __future__ import annotations

from typing import Any

import numpy as np

from src.simulation.physics import DRY_COMPOUNDS, get_circuit_spec
from src.simulation.race_env import (
    ACTION_PIT_HARD,
    ACTION_PIT_INTER,
    ACTION_PIT_MEDIUM,
    ACTION_PIT_SOFT,
    ACTION_STAY_OUT,
    F1RaceEnv,
)

COMPOUND_TO_ACTION: dict[str, int] = {
    "SOFT": ACTION_PIT_SOFT,
    "MEDIUM": ACTION_PIT_MEDIUM,
    "HARD": ACTION_PIT_HARD,
    "INTERMEDIATE": ACTION_PIT_INTER,
}


def estimate_finish_position(
    total_time_sec: float,
    reference_time_sec: float,
    grid_position: int,
    overtaking_difficulty: float,
) -> int:
    """Map race-time gain/loss vs reference strategy into expected finishing position."""
    delta_sec = reference_time_sec - total_time_sec
    sec_per_place = 2.6 + 2.4 * overtaking_difficulty
    pos_gain = int(round(delta_sec / sec_per_place))
    return int(np.clip(grid_position - pos_gain, 1, 20))


def simulate_plan_on_env(
    env_kwargs: dict[str, Any],
    pit_schedule: dict[int, str],
    seed: int = 42,
    auto_weather_switch: bool = True,
) -> dict[str, Any]:
    """Execute a deterministic pit schedule inside F1RaceEnv for apples-to-apples comparison."""
    env = F1RaceEnv(**env_kwargs)
    env.reset(seed=seed)
    terminated = False
    info: dict[str, Any] = {}
    while not terminated:
        lap = env.current_lap
        rain = env._current_rainfall()
        action = ACTION_STAY_OUT

        if auto_weather_switch and rain >= 0.2 and env.compound in DRY_COMPOUNDS and 2 <= lap < env.spec.total_laps:
            action = ACTION_PIT_INTER
        elif auto_weather_switch and rain < 0.2 and env.compound not in DRY_COMPOUNDS and 2 <= lap < env.spec.total_laps:
            action = ACTION_PIT_MEDIUM
        elif lap in pit_schedule:
            action = COMPOUND_TO_ACTION.get(pit_schedule[lap].upper(), ACTION_PIT_HARD)

        mask = env.action_masks()
        if not mask[action]:
            if not mask[ACTION_STAY_OUT]:
                action = int(np.argmax(mask))
            else:
                action = ACTION_STAY_OUT

        _, _, terminated, _, info = env.step(action)

    return {
        "total_time_sec": round(env.total_time_sec, 3),
        "stops_made": env.stops_made,
        "pit_laps": list(env.pit_laps),
        "stints": env.stints,
        "compounds_used": sorted(env.compounds_used),
        "two_compound_valid": bool(info.get("two_compound_valid", True)),
        "lap_history": env.lap_history,
    }


def run_fixed_1_stop(env_kwargs: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Standard 1-stop baseline (Medium -> Hard or Soft -> Hard at ~43% distance)."""
    spec = get_circuit_spec(str(env_kwargs.get("circuit", "bahrain")))
    start_c = str(env_kwargs.get("start_compound", "MEDIUM")).upper()
    pit_lap = int(round(spec.total_laps * (0.34 if start_c == "SOFT" else 0.44)))
    next_c = "HARD" if start_c != "HARD" else "MEDIUM"
    res = simulate_plan_on_env(env_kwargs, {pit_lap: next_c}, seed=seed)
    res["strategy_name"] = "Fixed 1-Stop"
    return res


def run_fixed_2_stop(env_kwargs: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Standard 2-stop baseline (Start -> Medium -> Hard at 28% and 62% distance)."""
    spec = get_circuit_spec(str(env_kwargs.get("circuit", "bahrain")))
    start_c = str(env_kwargs.get("start_compound", "MEDIUM")).upper()
    p1 = max(8, int(round(spec.total_laps * 0.28)))
    p2 = min(spec.total_laps - 8, int(round(spec.total_laps * 0.62)))
    c1 = "MEDIUM" if start_c != "MEDIUM" else "HARD"
    c2 = "HARD" if c1 == "MEDIUM" else "MEDIUM"
    res = simulate_plan_on_env(env_kwargs, {p1: c1, p2: c2}, seed=seed)
    res["strategy_name"] = "Fixed 2-Stop"
    return res


def run_dp_optimal_strategy(
    env_kwargs: dict[str, Any],
    seed: int = 42,
    return_top_k: int = 1,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Dynamic Programming / structured grid-search optimal pit strategy under exact race conditions."""
    spec = get_circuit_spec(str(env_kwargs.get("circuit", "bahrain")))
    total = spec.total_laps
    start_c = str(env_kwargs.get("start_compound", "MEDIUM")).upper()
    sc_lap = env_kwargs.get("sc_lap")
    vsc_lap = env_kwargs.get("vsc_lap")

    det_kwargs = dict(env_kwargs)
    det_kwargs["stochastic_noise"] = False

    candidates: list[tuple[str, dict[int, str]]] = []

    # Candidate 1-stop windows (including opportunistic SC/VSC lap)
    step1 = max(3, total // 14)
    one_stop_laps = list(range(max(8, int(total * 0.22)), min(total - 6, int(total * 0.72)), step1))
    if sc_lap is not None and 5 <= int(sc_lap) <= total - 5:
        one_stop_laps.append(int(sc_lap))
    if vsc_lap is not None and 5 <= int(vsc_lap) <= total - 5:
        one_stop_laps.append(int(vsc_lap))

    for p1 in sorted(set(one_stop_laps)):
        for c1 in DRY_COMPOUNDS:
            if c1 == start_c and env_kwargs.get("rainfall_mode", "dry") == "dry":
                continue
            candidates.append((f"1-Stop ({start_c[0]}-{c1[0]} L{p1})", {p1: c1}))

    # Candidate 2-stop windows
    step2 = max(5, total // 9)
    p1_grid = list(range(max(8, int(total * 0.20)), int(total * 0.44), step2))
    p2_grid = list(range(int(total * 0.52), min(total - 7, int(total * 0.78)), step2))
    if sc_lap is not None and 6 <= int(sc_lap) <= total - 6:
        if int(sc_lap) < total * 0.48:
            p1_grid.append(int(sc_lap))
        else:
            p2_grid.append(int(sc_lap))

    for p1 in sorted(set(p1_grid)):
        for p2 in sorted(set(p2_grid)):
            if p2 - p1 < 9:
                continue
            for c1, c2 in [("MEDIUM", "HARD"), ("HARD", "MEDIUM"), ("SOFT", "HARD"), ("HARD", "SOFT"), ("MEDIUM", "SOFT")]:
                if len({start_c, c1, c2} & set(DRY_COMPOUNDS)) < 2:
                    continue
                candidates.append((f"2-Stop ({start_c[0]}-{c1[0]}-{c2[0]} L{p1}/L{p2})", {p1: c1, p2: c2}))

    scored: list[tuple[float, str, dict[int, str]]] = []
    for label, sched in candidates:
        res = simulate_plan_on_env(det_kwargs, sched, seed=seed)
        if not res["two_compound_valid"]:
            continue
        scored.append((res["total_time_sec"], label, sched))

    scored.sort(key=lambda item: item[0])
    if not scored:
        fallback = run_fixed_1_stop(env_kwargs, seed=seed)
        fallback["strategy_name"] = "DP Optimal"
        return [fallback] if return_top_k > 1 else fallback

    results: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, ...]] = set()
    for _, label, sched in scored:
        sig = tuple(f"{k}:{v}" for k, v in sorted(sched.items()))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        # Re-evaluate with caller's exact env_kwargs (including stochastic noise if requested)
        final_res = simulate_plan_on_env(env_kwargs, sched, seed=seed)
        final_res["strategy_name"] = "DP Optimal" if len(results) == 0 else f"DP Alt #{len(results) + 1}"
        final_res["plan_label"] = label
        results.append(final_res)
        if len(results) >= return_top_k:
            break

    return results if return_top_k > 1 else results[0]
