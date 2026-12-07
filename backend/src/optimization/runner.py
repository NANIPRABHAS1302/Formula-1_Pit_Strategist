from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.optimization import abc, ga, pso
from src.optimization.baselines import (
    compute_dp_ground_truth,
    optimize_cmaes,
    optimize_de,
    optimize_random,
)
from src.optimization.constraints import OptimizationResult
from src.optimization.problem import F1Problem
from src.optimization.stats import aggregate_benchmark_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
REPORT_PATH = ROOT_DIR / "reports" / "optimization_benchmark.json"

ALGORITHM_REGISTRY: dict[str, Callable[[F1Problem, int, int], OptimizationResult]] = {
    "GA": ga.optimize,
    "PSO": pso.optimize,
    "ABC": abc.optimize,
    "DE": optimize_de,
    "CMA-ES": optimize_cmaes,
    "Random": optimize_random,
}


def compute_pareto_front(
    circuit: str,
    era: str = "2026",
    margins_c: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Compute epsilon-constraint Pareto frontier trading race time vs thermal margin."""
    margins = margins_c or [0.0, 3.0, 6.0, 10.0, 14.0, 18.0, 22.0]
    points: list[dict[str, Any]] = []
    for m in margins:
        prob = F1Problem(circuit=circuit, era=era, min_thermal_margin_c=m, qss_nodes=70)
        dp_res = compute_dp_ground_truth(prob)
        points.append(
            {
                "min_margin_constraint_c": m,
                "thermal_margin_c": dp_res.thermal_margin_c,
                "peak_temp_c": dp_res.peak_temp_c,
                "objective_sec": dp_res.objective,
                "expected_race_time_sec": dp_res.expected_race_time,
                "eta_c": dp_res.decoded["eta_c"],
                "theta_f": dp_res.decoded["theta_f"],
                "theta_r": dp_res.decoded["theta_r"],
                "stops": dp_res.decoded["stops"],
            }
        )
    return points


def run_benchmark(
    circuit: str = "bahrain",
    era: str = "2026",
    budget: int = 180,
    n_seeds: int = 30,
    algorithms: list[str] | None = None,
    save_report: bool = True,
) -> dict[str, Any]:
    """Run fair equal-budget, CRN, Deb-constrained benchmark across all metaheuristics & DP."""
    selected = algorithms or list(ALGORITHM_REGISTRY.keys())
    problem = F1Problem(circuit=circuit, era=era, n_scenarios=12, crn_seed=2026, qss_nodes=70)

    logger.info("Computing exact DP ground-truth reference for %s (%s)...", circuit, era)
    dp_ref = compute_dp_ground_truth(problem)
    logger.info(
        "DP reference: obj=%.3fs, E[T]=%.3fs, CVaR90=%.3fs, margin=%.2fC, stops=%s (%s)",
        dp_ref.objective,
        dp_ref.expected_race_time,
        dp_ref.cvar_90,
        dp_ref.thermal_margin_c,
        dp_ref.decoded["stops"],
        dp_ref.decoded["compounds"],
    )

    results_by_alg: dict[str, list[OptimizationResult]] = {}
    for alg_name in selected:
        fn = ALGORITHM_REGISTRY[alg_name]
        logger.info("Running %s across %d seeds (budget=%d evals)...", alg_name, n_seeds, budget)
        runs = [fn(problem, budget, seed) for seed in range(1, n_seeds + 1)]
        results_by_alg[alg_name] = runs

    stats = aggregate_benchmark_stats(results_by_alg, dp_objective=dp_ref.objective, budget=budget)
    pareto = compute_pareto_front(circuit=circuit, era=era)

    best_alg_name = stats["winner_algorithm"]
    best_run = min(
        results_by_alg[best_alg_name],
        key=lambda r: (0 if r.best.feasible else 1, r.best.total_violation, r.best.objective),
    )

    payload: dict[str, Any] = {
        "circuit": problem.circuit,
        "circuit_name": problem.track_profile.name,
        "era": era,
        "budget": budget,
        "n_seeds": n_seeds,
        "crn_scenarios": len(problem.scenarios),
        "lambda_cvar": problem.lambda_cvar,
        "protocol": "Equal evaluation budget, Deb parameter-free feasibility rules, shared CRN Safety Car scenarios, Wilcoxon signed-rank + Holm-Bonferroni correction.",
        "dp_reference": {
            "objective": dp_ref.objective,
            "expected_race_time": dp_ref.expected_race_time,
            "cvar_90": dp_ref.cvar_90,
            "thermal_margin_c": dp_ref.thermal_margin_c,
            "peak_temp_c": dp_ref.peak_temp_c,
            "delta_t_aero_sec": dp_ref.delta_t_aero_sec,
            "decoded": dp_ref.decoded,
        },
        "best_metaheuristic_solution": {
            "algorithm": best_alg_name,
            "seed": best_run.seed,
            "objective": best_run.best.objective,
            "dp_gap_sec": round(max(0.0, best_run.best.objective - dp_ref.objective), 4),
            "feasible": best_run.best.feasible,
            "thermal_margin_c": best_run.best.thermal_margin_c,
            "decoded": best_run.best.decoded,
        },
        **stats,
        "pareto_front": pareto,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    if save_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved optimization benchmark report to %s", REPORT_PATH)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30-seed Soft Computing F1 optimization benchmark.")
    parser.add_argument("--circuit", type=str, default="bahrain")
    parser.add_argument("--era", type=str, default="2026")
    parser.add_argument("--budget", type=int, default=180)
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    run_benchmark(circuit=args.circuit, era=args.era, budget=args.budget, n_seeds=args.seeds, save_report=True)


if __name__ == "__main__":
    main()
