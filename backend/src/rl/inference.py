from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO

from src.simulation.baselines import (
    estimate_finish_position,
    run_dp_optimal_strategy,
    run_fixed_1_stop,
    run_fixed_2_stop,
    simulate_plan_on_env,
)
from src.simulation.physics import get_circuit_spec
from src.simulation.race_env import F1RaceEnv


class PitStrategistInference:
    """Fast strategy rollout engine combining trained MaskablePPO policy and DP optimal baseline."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path
        self.policy: MaskablePPO | None = None
        if model_path is not None and model_path.exists():
            self.policy = MaskablePPO.load(str(model_path))

    @property
    def policy_loaded(self) -> bool:
        return self.policy is not None

    def rollout_rl(self, env_kwargs: dict[str, Any], seed: int = 42) -> dict[str, Any]:
        """Run trained MaskablePPO policy (or adaptive DP fallback if model file missing)."""
        if self.policy is None:
            dp = run_dp_optimal_strategy(env_kwargs, seed=seed)
            assert isinstance(dp, dict)
            dp["strategy_name"] = "MaskablePPO (RL)"
            dp["policy_source"] = "dp_fallback"
            return dp

        env = F1RaceEnv(**env_kwargs)
        obs, _ = env.reset(seed=seed)
        terminated = False
        info: dict[str, Any] = {}
        while not terminated:
            action, _ = self.policy.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, terminated, _, info = env.step(int(action))

        return {
            "strategy_name": "MaskablePPO (RL)",
            "policy_source": "maskable_ppo",
            "total_time_sec": round(env.total_time_sec, 3),
            "stops_made": env.stops_made,
            "pit_laps": list(env.pit_laps),
            "stints": env.stints,
            "compounds_used": sorted(env.compounds_used),
            "two_compound_valid": bool(info.get("two_compound_valid", True)),
            "lap_history": env.lap_history,
        }

    def compare_strategies(
        self,
        circuit: str = "bahrain",
        start_compound: str = "MEDIUM",
        grid_position: int = 5,
        track_temp: float | None = None,
        rainfall_mode: str = "dry",
        sc_lap: int | None = None,
        vsc_lap: int | None = None,
        gap_ahead_init: float = 1.4,
        constructor_pace_offset: float = -0.15,
        reg_era: str = "2022-2025",
        seed: int = 42,
    ) -> dict[str, Any]:
        spec = get_circuit_spec(circuit)
        env_kwargs = {
            "circuit": spec.key,
            "start_compound": start_compound.upper(),
            "grid_position": grid_position,
            "track_temp": track_temp if track_temp is not None else spec.default_track_temp,
            "rainfall_mode": rainfall_mode,
            "sc_lap": sc_lap,
            "vsc_lap": vsc_lap,
            "gap_ahead_init": gap_ahead_init,
            "constructor_pace_offset": constructor_pace_offset,
            "reg_era": reg_era,
            "randomize_domain": False,
            "stochastic_noise": False,
        }

        rl_res = self.rollout_rl(env_kwargs, seed=seed)
        dp_res = run_dp_optimal_strategy(env_kwargs, seed=seed)
        assert isinstance(dp_res, dict)
        f1_res = run_fixed_1_stop(env_kwargs, seed=seed)
        f2_res = run_fixed_2_stop(env_kwargs, seed=seed)

        ref_time = float(min(f1_res["total_time_sec"], f2_res["total_time_sec"]))
        strategies = [rl_res, dp_res, f1_res, f2_res]
        for s in strategies:
            s["delta_vs_best_fixed_sec"] = round(float(s["total_time_sec"]) - ref_time, 3)
            s["expected_finish_position"] = estimate_finish_position(
                float(s["total_time_sec"]),
                ref_time,
                grid_position,
                spec.overtaking_difficulty,
            )

        best_strat = min(strategies, key=lambda x: x["total_time_sec"])
        return {
            "circuit": spec.key,
            "circuit_name": spec.name,
            "total_laps": spec.total_laps,
            "is_street": spec.is_street,
            "pit_loss_sec": spec.pit_loss_sec,
            "reg_era": reg_era,
            "recommended_strategy": best_strat["strategy_name"],
            "rl_vs_fixed_1stop_gain_sec": round(float(f1_res["total_time_sec"]) - float(rl_res["total_time_sec"]), 3),
            "rl_vs_fixed_2stop_gain_sec": round(float(f2_res["total_time_sec"]) - float(rl_res["total_time_sec"]), 3),
            "rl_gap_to_dp_sec": round(float(rl_res["total_time_sec"]) - float(dp_res["total_time_sec"]), 3),
            "strategies": strategies,
        }

    def run_what_if_safety_car(
        self,
        circuit: str,
        sc_lap: int,
        start_compound: str = "MEDIUM",
        grid_position: int = 5,
        track_temp: float | None = None,
        rainfall_mode: str = "dry",
        gap_ahead_init: float = 1.4,
        constructor_pace_offset: float = -0.15,
        reg_era: str = "2022-2025",
    ) -> dict[str, Any]:
        """Compare strategy with a Safety Car injected on `sc_lap` vs clean green-flag race."""
        spec = get_circuit_spec(circuit)
        clamped_lap = int(np.clip(sc_lap, 2, max(2, spec.total_laps - 2)))

        green = self.compare_strategies(
            circuit=spec.key,
            start_compound=start_compound,
            grid_position=grid_position,
            track_temp=track_temp,
            rainfall_mode=rainfall_mode,
            sc_lap=None,
            gap_ahead_init=gap_ahead_init,
            constructor_pace_offset=constructor_pace_offset,
            reg_era=reg_era,
        )
        sc_run = self.compare_strategies(
            circuit=spec.key,
            start_compound=start_compound,
            grid_position=grid_position,
            track_temp=track_temp,
            rainfall_mode=rainfall_mode,
            sc_lap=clamped_lap,
            gap_ahead_init=gap_ahead_init,
            constructor_pace_offset=constructor_pace_offset,
            reg_era=reg_era,
        )

        # Evaluate explicit "Box on SC Lap" vs "Stay Out under SC"
        sc_env_kwargs = {
            "circuit": spec.key,
            "start_compound": start_compound.upper(),
            "grid_position": grid_position,
            "track_temp": track_temp if track_temp is not None else spec.default_track_temp,
            "rainfall_mode": rainfall_mode,
            "sc_lap": clamped_lap,
            "gap_ahead_init": gap_ahead_init,
            "constructor_pace_offset": constructor_pace_offset,
            "reg_era": reg_era,
            "randomize_domain": False,
            "stochastic_noise": False,
        }
        next_comp = "HARD" if start_compound.upper() != "HARD" else "MEDIUM"
        box_under_sc = simulate_plan_on_env(sc_env_kwargs, {clamped_lap: next_comp}, seed=42)
        stay_out_plan = run_fixed_1_stop(sc_env_kwargs, seed=42)
        pit_savings = round(float(stay_out_plan["total_time_sec"]) - float(box_under_sc["total_time_sec"]), 3)
        call = "BOX_UNDER_SC" if pit_savings > 1.5 else "STAY_OUT"

        return {
            "circuit": spec.key,
            "circuit_name": spec.name,
            "sc_lap": clamped_lap,
            "total_laps": spec.total_laps,
            "recommended_call": call,
            "box_under_sc_compound": next_comp,
            "estimated_sc_pit_advantage_sec": pit_savings,
            "sc_pit_loss_sec": round(spec.pit_loss_sec * 0.54, 2),
            "green_pit_loss_sec": spec.pit_loss_sec,
            "sc_scenario": sc_run,
            "green_baseline": green,
        }

    def run_next_race_planner(
        self,
        circuit: str,
        grid_position: int = 6,
        track_temp: float | None = None,
        reg_era: str = "2022-2025",
        constructor_pace_offset: float = -0.15,
        n_seeds: int = 100,
    ) -> dict[str, Any]:
        """100-seed Monte Carlo pre-race planner returning top 3 strategies & driver finish projection."""
        spec = get_circuit_spec(circuit)
        t_temp = track_temp if track_temp is not None else spec.default_track_temp

        base_kwargs = {
            "circuit": spec.key,
            "start_compound": "MEDIUM",
            "grid_position": grid_position,
            "track_temp": t_temp,
            "rainfall_mode": "dry",
            "gap_ahead_init": 1.3 if grid_position > 1 else 3.5,
            "constructor_pace_offset": constructor_pace_offset,
            "reg_era": reg_era,
            "randomize_domain": False,
            "stochastic_noise": False,
        }
        top_dp = run_dp_optimal_strategy(base_kwargs, seed=42, return_top_k=3)
        assert isinstance(top_dp, list)

        # Build candidate plans: top DP plans + Soft-start 2-stop + RL adaptive policy
        candidate_specs: list[tuple[str, str, dict[int, str] | None]] = []
        for idx, dp in enumerate(top_dp[:2]):
            sched = {int(s["end_lap"]): str(dp["stints"][i + 1]["compound"]) for i, s in enumerate(dp["stints"][:-1])}
            candidate_specs.append((dp.get("plan_label", f"DP Strategy #{idx + 1}"), "MEDIUM", sched))

        # Add Soft-start aggressive alternative
        p1 = max(10, int(spec.total_laps * 0.25))
        p2 = min(spec.total_laps - 10, int(spec.total_laps * 0.58))
        candidate_specs.append((f"Aggressive 2-Stop (S-M-H L{p1}/L{p2})", "SOFT", {p1: "MEDIUM", p2: "HARD"}))
        candidate_specs.append(("MaskablePPO Adaptive Policy", "MEDIUM", None))

        rng = np.random.default_rng(777)
        # Pre-sample n_seeds shared stochastic race conditions (SC, weather, temperature drift)
        seed_conditions = []
        for s in range(n_seeds):
            sc_l = int(rng.integers(8, max(10, spec.total_laps - 8))) if rng.random() < spec.sc_base_rate else None
            rain_m = "mixed" if rng.random() < (0.22 if spec.key in {"silverstone", "spa", "interlagos"} else 0.08) else "dry"
            temp_s = float(np.clip(t_temp + rng.normal(0.0, 2.5), 14.0, 50.0))
            seed_conditions.append((s + 1, sc_l, rain_m, temp_s))

        # Evaluate each candidate across the exact same 100 stochastic seeds
        evaluated: list[dict[str, Any]] = []
        all_times_matrix: list[np.ndarray] = []

        for name, start_c, sched in candidate_specs:
            times = np.zeros(n_seeds, dtype=np.float64)
            stops_list = np.zeros(n_seeds, dtype=np.int32)
            sample_stints: list[dict[str, Any]] = []

            for i, (seed_val, sc_l, rain_m, temp_s) in enumerate(seed_conditions):
                kw = {
                    **base_kwargs,
                    "start_compound": start_c,
                    "track_temp": temp_s,
                    "rainfall_mode": rain_m,
                    "sc_lap": sc_l,
                    "stochastic_noise": True,
                }
                if sched is None:
                    res = self.rollout_rl(kw, seed=seed_val)
                else:
                    res = simulate_plan_on_env(kw, sched, seed=seed_val)
                times[i] = float(res["total_time_sec"])
                stops_list[i] = int(res["stops_made"])
                if i == 0:
                    sample_stints = res["stints"]

            all_times_matrix.append(times)
            evaluated.append(
                {
                    "strategy_name": name,
                    "start_compound": start_c,
                    "avg_stops": round(float(stops_list.mean()), 2),
                    "mean_race_time_sec": round(float(times.mean()), 3),
                    "p10_race_time_sec": round(float(np.percentile(times, 10)), 3),
                    "p90_race_time_sec": round(float(np.percentile(times, 90)), 3),
                    "stints_preview": sample_stints,
                    "_times": times,
                }
            )

        # Compute baseline median time to project realistic driver finishing position distribution
        median_ref = float(np.median(np.vstack(all_times_matrix)))
        for item in evaluated:
            times = item.pop("_times")
            finishes = np.array(
                [
                    estimate_finish_position(float(t), median_ref, grid_position, spec.overtaking_difficulty)
                    for t in times
                ]
            )
            item["expected_finish_position"] = round(float(finishes.mean()), 2)
            item["podium_probability"] = round(float(np.mean(finishes <= 3)), 3)
            item["points_probability"] = round(float(np.mean(finishes <= 10)), 3)
            item["win_probability"] = round(float(np.mean(finishes == 1)), 3)
            item["finish_distribution"] = [
                {"position": int(p), "probability": round(float(np.mean(finishes == p)), 3)}
                for p in range(max(1, grid_position - 4), min(20, grid_position + 5) + 1)
            ]

        evaluated.sort(key=lambda x: x["mean_race_time_sec"])
        top3 = evaluated[:3]
        best = top3[0]

        return {
            "circuit": spec.key,
            "circuit_name": spec.name,
            "country": spec.country,
            "total_laps": spec.total_laps,
            "is_street": spec.is_street,
            "grid_position": grid_position,
            "track_temp": t_temp,
            "reg_era": reg_era,
            "n_seeds": n_seeds,
            "sc_probability_circuit": spec.sc_base_rate,
            "expected_finish_position": best["expected_finish_position"],
            "podium_probability": best["podium_probability"],
            "points_probability": best["points_probability"],
            "top_strategies": top3,
        }
