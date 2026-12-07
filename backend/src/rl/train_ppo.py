from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from src.data.build_dataset import ROOT_DIR
from src.data.sample_generator import CIRCUITS
from src.models.train_all import update_metrics_report
from src.simulation.baselines import run_dp_optimal_strategy, run_fixed_1_stop, run_fixed_2_stop
from src.simulation.physics import get_circuit_spec, load_real_telemetry_priors
from src.simulation.race_env import F1RaceEnv

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def mask_fn(env: F1RaceEnv) -> np.ndarray:
    return env.action_masks()


def make_masked_env(**kwargs: Any) -> ActionMasker:
    env = F1RaceEnv(**kwargs)
    return ActionMasker(env, mask_fn)


def evaluate_policy_over_seeds(
    model: MaskablePPO,
    n_seeds: int = 100,
) -> dict[str, Any]:
    """Benchmark MaskablePPO against Fixed 1-Stop, Fixed 2-Stop, and DP Optimal over N seeds."""
    circuit_keys = list(CIRCUITS.keys())
    rng = np.random.default_rng(12345)

    ppo_times: list[float] = []
    f1_times: list[float] = []
    f2_times: list[float] = []
    dp_times: list[float] = []
    ppo_valid_count = 0
    beats_f1 = 0
    beats_f2 = 0
    beats_best_fixed = 0

    for seed in range(1, n_seeds + 1):
        ckey = str(circuit_keys[(seed - 1) % len(circuit_keys)])
        spec = get_circuit_spec(ckey)
        start_c = str(rng.choice(["SOFT", "MEDIUM"], p=[0.30, 0.70]))
        sc_lap = int(rng.integers(10, max(12, spec.total_laps - 10))) if rng.random() < spec.sc_base_rate else None
        rain_mode = "mixed" if rng.random() < 0.12 else "dry"
        track_temp = float(np.clip(spec.default_track_temp + rng.normal(0.0, 3.0), 16.0, 48.0))
        gap_init = float(rng.uniform(0.7, 3.5))

        env_kwargs = {
            "circuit": ckey,
            "start_compound": start_c,
            "track_temp": track_temp,
            "rainfall_mode": rain_mode,
            "sc_lap": sc_lap,
            "gap_ahead_init": gap_init,
            "randomize_domain": False,
            "stochastic_noise": False,
        }

        # Roll out MaskablePPO
        eval_env = F1RaceEnv(**env_kwargs)
        obs, _ = eval_env.reset(seed=seed)
        terminated = False
        info: dict[str, Any] = {}
        while not terminated:
            action, _ = model.predict(obs, action_masks=eval_env.action_masks(), deterministic=True)
            obs, _, terminated, _, info = eval_env.step(int(action))
        t_ppo = float(eval_env.total_time_sec)
        if info.get("two_compound_valid", False):
            ppo_valid_count += 1

        t_f1 = float(run_fixed_1_stop(env_kwargs, seed=seed)["total_time_sec"])
        t_f2 = float(run_fixed_2_stop(env_kwargs, seed=seed)["total_time_sec"])
        t_dp = float(run_dp_optimal_strategy(env_kwargs, seed=seed)["total_time_sec"])

        ppo_times.append(t_ppo)
        f1_times.append(t_f1)
        f2_times.append(t_f2)
        dp_times.append(t_dp)

        if t_ppo <= t_f1:
            beats_f1 += 1
        if t_ppo <= t_f2:
            beats_f2 += 1
        if t_ppo <= min(t_f1, t_f2):
            beats_best_fixed += 1

    ppo_arr = np.array(ppo_times)
    f1_arr = np.array(f1_times)
    f2_arr = np.array(f2_times)
    dp_arr = np.array(dp_times)

    return {
        "eval_seeds": n_seeds,
        "ppo_mean_race_time_sec": round(float(ppo_arr.mean()), 3),
        "fixed_1stop_mean_race_time_sec": round(float(f1_arr.mean()), 3),
        "fixed_2stop_mean_race_time_sec": round(float(f2_arr.mean()), 3),
        "dp_optimal_mean_race_time_sec": round(float(dp_arr.mean()), 3),
        "ppo_gain_vs_1stop_sec": round(float((f1_arr - ppo_arr).mean()), 3),
        "ppo_gain_vs_2stop_sec": round(float((f2_arr - ppo_arr).mean()), 3),
        "ppo_gap_to_dp_sec": round(float((ppo_arr - dp_arr).mean()), 3),
        "ppo_win_rate_vs_1stop": round(beats_f1 / n_seeds, 4),
        "ppo_win_rate_vs_2stop": round(beats_f2 / n_seeds, 4),
        "ppo_win_rate_vs_best_fixed": round(beats_best_fixed / n_seeds, 4),
        "two_compound_compliance_rate": round(ppo_valid_count / n_seeds, 4),
    }


def train_ppo_agent(total_timesteps: int | None = None, eval_seeds: int | None = None) -> dict[str, Any]:
    with (ROOT_DIR / "config" / "config.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rl_cfg = cfg["rl"]
    steps = int(total_timesteps or rl_cfg.get("total_timesteps", 45000))
    n_seeds = int(eval_seeds or rl_cfg.get("eval_seeds", 100))
    model_path = ROOT_DIR / rl_cfg.get("model_path", "backend/models/ppo_pit_strategist.zip")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    train_env = make_masked_env(randomize_domain=True, stochastic_noise=True)
    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        learning_rate=float(rl_cfg.get("learning_rate", 3e-4)),
        n_steps=int(rl_cfg.get("n_steps", 512)),
        batch_size=int(rl_cfg.get("batch_size", 64)),
        gamma=float(rl_cfg.get("gamma", 0.995)),
        gae_lambda=float(rl_cfg.get("gae_lambda", 0.95)),
        clip_range=float(rl_cfg.get("clip_range", 0.2)),
        ent_coef=float(rl_cfg.get("ent_coef", 0.015)),
        policy_kwargs={"net_arch": [128, 128]},
        seed=int(cfg["project"].get("random_seed", 42)),
        verbose=0,
    )

    logger.info("Training MaskablePPO for %d timesteps on randomized F1RaceEnv...", steps)
    model.learn(total_timesteps=steps)
    model.save(str(model_path))
    logger.info("Saved trained MaskablePPO policy to %s", model_path)

    logger.info("Benchmarking MaskablePPO vs Fixed 1-Stop, Fixed 2-Stop, and DP Optimal over %d seeds...", n_seeds)
    bench = evaluate_policy_over_seeds(model, n_seeds=n_seeds)
    bench["total_timesteps"] = steps
    priors = load_real_telemetry_priors()
    bench["physics_priors_source"] = str(priors.get("data_source", "default_circuit_specs"))
    logger.info(
        "RL Benchmark (%d seeds): PPO gain vs 1-Stop=%.2fs, vs 2-Stop=%.2fs, gap to DP=%.2fs, compliance=%.1f%%",
        n_seeds,
        bench["ppo_gain_vs_1stop_sec"],
        bench["ppo_gain_vs_2stop_sec"],
        bench["ppo_gap_to_dp_sec"],
        bench["two_compound_compliance_rate"] * 100.0,
    )

    report_path = ROOT_DIR / cfg["models"]["reports_path"]
    update_metrics_report({"rl_benchmark": bench}, report_path)
    return bench


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MaskablePPO pit strategist and benchmark over 100 seeds.")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--eval-seeds", type=int, default=None)
    args = parser.parse_args()
    train_ppo_agent(total_timesteps=args.timesteps, eval_seeds=args.eval_seeds)


if __name__ == "__main__":
    main()
