from __future__ import annotations

import numpy as np

from src.rl.inference import PitStrategistInference
from src.simulation.baselines import run_dp_optimal_strategy, run_fixed_1_stop, run_fixed_2_stop
from src.simulation.constructors_sim import get_constructors_standings, simulate_championship_monte_carlo
from src.simulation.physics import (
    compute_dirty_air_penalty,
    compute_pit_loss,
    compute_weather_crossover_penalty,
    get_circuit_spec,
    has_satisfied_two_compound_rule,
)
from src.simulation.race_env import ACTION_STAY_OUT, F1RaceEnv


def test_pit_loss_and_two_compound_rules() -> None:
    spec = get_circuit_spec("singapore")
    green = compute_pit_loss(spec, safety_car=False, vsc=False)
    vsc = compute_pit_loss(spec, safety_car=False, vsc=True)
    sc = compute_pit_loss(spec, safety_car=True, vsc=False)

    assert sc < vsc < green
    assert compute_dirty_air_penalty(0.6, spec.overtaking_difficulty) > 0.0
    assert compute_dirty_air_penalty(2.5, spec.overtaking_difficulty) == 0.0

    # Dry slick on wet track has steep crossover penalty
    assert compute_weather_crossover_penalty("SOFT", 0.8) > compute_weather_crossover_penalty("INTERMEDIATE", 0.8)
    assert not has_satisfied_two_compound_rule({"MEDIUM"}, wet_race=False)
    assert has_satisfied_two_compound_rule({"MEDIUM", "HARD"}, wet_race=False)
    assert has_satisfied_two_compound_rule({"INTERMEDIATE"}, wet_race=True)


def test_race_env_action_masks_enforce_two_compound_rule() -> None:
    env = F1RaceEnv(circuit="bahrain", start_compound="MEDIUM", stochastic_noise=False)
    env.reset(seed=42)
    terminated = False
    info = {}
    while not terminated:
        mask = env.action_masks()
        assert mask.shape == (5,)
        assert mask.any()
        # Try to stay out every lap; mask MUST force a legal second-compound stop before finish
        action = ACTION_STAY_OUT if mask[ACTION_STAY_OUT] else int(np.argmax(mask))
        _, _, terminated, _, info = env.step(action)

    assert info["two_compound_valid"] is True
    assert len(info["compounds_used"]) >= 2


def test_dp_optimal_beats_or_matches_fixed_baselines_and_what_if_sc() -> None:
    env_kwargs = {
        "circuit": "bahrain",
        "start_compound": "MEDIUM",
        "grid_position": 5,
        "rainfall_mode": "dry",
        "stochastic_noise": False,
    }
    f1 = run_fixed_1_stop(env_kwargs, seed=42)
    f2 = run_fixed_2_stop(env_kwargs, seed=42)
    dp = run_dp_optimal_strategy(env_kwargs, seed=42)
    assert isinstance(dp, dict)
    assert dp["two_compound_valid"] is True
    assert dp["total_time_sec"] <= min(f1["total_time_sec"], f2["total_time_sec"]) + 1.5

    engine = PitStrategistInference(model_path=None)
    what_if = engine.run_what_if_safety_car(circuit="singapore", sc_lap=24)
    assert what_if["sc_pit_loss_sec"] < what_if["green_pit_loss_sec"]
    assert what_if["recommended_call"] in {"BOX_UNDER_SC", "STAY_OUT"}


def test_constructors_monte_carlo_probabilities_sum_to_one() -> None:
    standings_25 = get_constructors_standings(season=2025, try_live=False)
    assert len(standings_25) == 10
    standings_26 = get_constructors_standings(season=2026, try_live=False)
    assert len(standings_26) == 11
    assert {"audi", "cadillac"}.issubset({s["constructorRef"] for s in standings_26})

    proj = simulate_championship_monte_carlo(n_sims=150, remaining_races=6, reg_era="2026", seed=42)
    total_win_prob = sum(c["championship_win_prob"] for c in proj["constructors"])
    assert 0.98 <= total_win_prob <= 1.02
    assert len(proj["drivers"]) == 22
