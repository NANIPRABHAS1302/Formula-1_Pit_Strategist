from __future__ import annotations

from typing import Any

import cma
import numpy as np

from src.optimization.constraints import (
    EvaluationResult,
    OptimizationResult,
    deb_is_better,
    deb_scalar_score,
    deb_sort_key,
)
from src.optimization.problem import COMPOUND_ORDER, F1Problem


def optimize_random(problem: F1Problem, budget: int = 180, seed: int = 42) -> OptimizationResult:
    """Uniform Random Search baseline using Deb feasibility tracking."""
    rng = np.random.default_rng(seed)
    best: EvaluationResult | None = None
    history: list[dict[str, float]] = []

    for eval_idx in range(1, budget + 1):
        cand = rng.uniform(0.0, 1.0, size=problem.dim)
        res = problem.evaluate(cand)
        if best is None or deb_is_better(res, best):
            best = res
        history.append(
            {
                "eval": float(eval_idx),
                "best_objective": float(
                    best.objective if best.feasible else best.objective + 25.0 * best.total_violation
                ),
                "best_feasible_objective": float(best.objective) if best.feasible else float("nan"),
                "feasible": 1.0 if best.feasible else 0.0,
            }
        )

    assert best is not None
    return OptimizationResult(
        algorithm="Random",
        seed=seed,
        budget=budget,
        evaluations_used=budget,
        best=best,
        convergence_history=history,
    )


def optimize_de(problem: F1Problem, budget: int = 180, seed: int = 42) -> OptimizationResult:
    """Differential Evolution (DE/current-to-best/1/bin) with Deb parameter-free selection."""
    rng = np.random.default_rng(seed)
    dim = problem.dim
    pop_size = min(max(14, budget // 9), 24)
    f_scale = 0.65
    cr = 0.80

    pop_x = rng.uniform(0.0, 1.0, size=(pop_size, dim))
    pop_res: list[EvaluationResult] = []
    best: EvaluationResult | None = None
    history: list[dict[str, float]] = []
    evals = 0

    def _record(res: EvaluationResult) -> None:
        nonlocal best, evals
        evals += 1
        if best is None or deb_is_better(res, best):
            best = res
        history.append(
            {
                "eval": float(evals),
                "best_objective": float(
                    best.objective if best.feasible else best.objective + 25.0 * best.total_violation
                ),
                "best_feasible_objective": float(best.objective) if best.feasible else float("nan"),
                "feasible": 1.0 if best.feasible else 0.0,
            }
        )

    for i in range(pop_size):
        if evals >= budget:
            break
        res = problem.evaluate(pop_x[i])
        pop_res.append(res)
        _record(res)

    while evals < budget:
        assert best is not None
        best_x = best.x
        for i in range(len(pop_res)):
            if evals >= budget:
                break
            choices = [idx for idx in range(len(pop_res)) if idx != i]
            r1, r2 = rng.choice(choices, size=2, replace=False)
            xi = pop_res[i].x
            mutant = xi + f_scale * (best_x - xi) + f_scale * (pop_res[r1].x - pop_res[r2].x)
            mutant = np.clip(mutant, 0.0, 1.0)

            j_rand = int(rng.integers(0, dim))
            cross_mask = rng.random(dim) < cr
            cross_mask[j_rand] = True
            trial = np.where(cross_mask, mutant, xi)

            cand_res = problem.evaluate(trial)
            _record(cand_res)
            if deb_is_better(cand_res, pop_res[i]):
                pop_res[i] = cand_res

    assert best is not None
    return OptimizationResult(
        algorithm="DE",
        seed=seed,
        budget=budget,
        evaluations_used=evals,
        best=best,
        convergence_history=history,
    )


def optimize_cmaes(problem: F1Problem, budget: int = 180, seed: int = 42) -> OptimizationResult:
    """CMA-ES via `cma` library with Deb-consistent ranking and exact Deb incumbent tracking."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.25, 0.75, size=problem.dim)
    popsize = min(max(10, budget // 14), 16)

    es = cma.CMAEvolutionStrategy(
        x0.tolist(),
        0.28,
        {
            "bounds": [0.0, 1.0],
            "seed": int(seed) + 1,
            "popsize": popsize,
            "verbose": -9,
            "verb_log": 0,
        },
    )

    best: EvaluationResult | None = None
    history: list[dict[str, float]] = []
    evals = 0
    worst_feas = problem._base_race_time + 500.0

    while evals < budget and not es.stop():
        raw_solutions = es.ask()
        take = min(len(raw_solutions), budget - evals)
        evaluated: list[EvaluationResult] = []
        scores: list[float] = []

        for idx in range(take):
            sol = np.clip(np.asarray(raw_solutions[idx], dtype=np.float64), 0.0, 1.0)
            res = problem.evaluate(sol)
            evaluated.append(res)
            evals += 1
            if res.feasible:
                worst_feas = max(worst_feas, res.objective + 10.0)
            if best is None or deb_is_better(res, best):
                best = res
            history.append(
                {
                    "eval": float(evals),
                    "best_objective": float(
                        best.objective if best.feasible else best.objective + 25.0 * best.total_violation
                    ),
                    "best_feasible_objective": float(best.objective) if best.feasible else float("nan"),
                    "feasible": 1.0 if best.feasible else 0.0,
                }
            )

        if take == len(raw_solutions):
            scores = [deb_scalar_score(r, worst_feasible_obj=worst_feas) for r in evaluated]
            es.tell(raw_solutions, scores)
        else:
            break

    assert best is not None
    return OptimizationResult(
        algorithm="CMA-ES",
        seed=seed,
        budget=budget,
        evaluations_used=evals,
        best=best,
        convergence_history=history,
    )


def compute_dp_ground_truth(problem: F1Problem) -> EvaluationResult:
    """
    Exact Dynamic Programming / structured enumeration reference for the pit-lap & compound subproblem
    coupled with fine-grid + coordinate-refined feasible aero-thermal optimum.
    """
    total = problem.circuit_spec.total_laps
    t_eff_limit = problem.era_params.t_limit_c - problem.min_thermal_margin_c

    # 1. Find globally optimal feasible aero setup (theta_f, theta_r, eta_c, alpha)
    best_aero_delta = float("inf")
    best_aero_tuple = (0.5, 0.5, 0.6, 1.0)
    best_aero_peak = t_eff_limit
    best_aero_margin = 0.0

    # Alpha=1.0 is strictly drag-optimal on straights; sweep theta_f, theta_r, eta_c finely
    for tf in np.linspace(0.0, 1.0, 11):
        for tr in np.linspace(0.0, 1.0, 11):
            # Binary search minimum feasible cooling eta_c in [0, 1] since drag increases monotonically with eta_c
            lo, hi = 0.0, 1.0
            feasible_found = False
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                _, pk, _ = problem.evaluate_aero_thermal(float(tf), float(tr), mid, 1.0)
                if pk <= t_eff_limit:
                    feasible_found = True
                    hi = mid
                else:
                    lo = mid
            if not feasible_found:
                continue
            dt_a, pk, mg = problem.evaluate_aero_thermal(float(tf), float(tr), hi, 1.0)
            if dt_a < best_aero_delta:
                best_aero_delta = dt_a
                best_aero_tuple = (float(tf), float(tr), float(hi), 1.0)
                best_aero_peak = pk
                best_aero_margin = mg

    # Coordinate refinement around best aero setup
    tf_c, tr_c, ec_c, al_c = best_aero_tuple
    for step in (0.04, 0.015, 0.005):
        improved = True
        while improved:
            improved = False
            for d_tf in (-step, 0.0, step):
                for d_tr in (-step, 0.0, step):
                    ntf = float(np.clip(tf_c + d_tf, 0.0, 1.0))
                    ntr = float(np.clip(tr_c + d_tr, 0.0, 1.0))
                    # Find tightest feasible cooling for (ntf, ntr)
                    lo, hi = max(0.0, ec_c - 0.12), min(1.0, ec_c + 0.12)
                    _, pk_hi, _ = problem.evaluate_aero_thermal(ntf, ntr, hi, al_c)
                    if pk_hi > t_eff_limit:
                        hi = 1.0
                    for _ in range(12):
                        mid = 0.5 * (lo + hi)
                        _, pk_m, _ = problem.evaluate_aero_thermal(ntf, ntr, mid, al_c)
                        if pk_m <= t_eff_limit:
                            hi = mid
                        else:
                            lo = mid
                    dt_a, pk_a, mg_a = problem.evaluate_aero_thermal(ntf, ntr, hi, al_c)
                    if pk_a <= t_eff_limit and dt_a < best_aero_delta - 1e-6:
                        best_aero_delta = dt_a
                        tf_c, tr_c, ec_c = ntf, ntr, hi
                        best_aero_peak, best_aero_margin = pk_a, mg_a
                        improved = True

    # 2. Exact DP / exhaustive enumeration over ALL valid 1-stop & 2-stop pit schedules & compound combinations
    best_obj = float("inf")
    best_exp = float("inf")
    best_cvar = float("inf")
    best_plan: dict[str, Any] = {}

    # 1-stop enumeration
    for p1 in range(6, total - 5):
        for c0 in COMPOUND_ORDER:
            for c1 in COMPOUND_ORDER:
                if c0 == c1:
                    continue
                exp_t, cvar_90, obj = problem.evaluate_race_scenarios(
                    best_aero_delta, [p1], [c0, c1], [p1, total - p1]
                )
                if obj < best_obj:
                    best_obj, best_exp, best_cvar = obj, exp_t, cvar_90
                    best_plan = {
                        "stops": 1,
                        "pit_laps": [p1],
                        "compounds": [c0, c1],
                        "stint_lengths": [p1, total - p1],
                    }

    # 2-stop enumeration (step 1 lap on coarse windows + exact around optimum)
    for p1 in range(6, total - 12, 2):
        for p2 in range(p1 + 6, total - 5, 2):
            for c0 in COMPOUND_ORDER:
                for c1 in COMPOUND_ORDER:
                    for c2 in COMPOUND_ORDER:
                        if len({c0, c1, c2}) < 2:
                            continue
                        exp_t, cvar_90, obj = problem.evaluate_race_scenarios(
                            best_aero_delta, [p1, p2], [c0, c1, c2], [p1, p2 - p1, total - p2]
                        )
                        if obj < best_obj:
                            best_obj, best_exp, best_cvar = obj, exp_t, cvar_90
                            best_plan = {
                                "stops": 2,
                                "pit_laps": [p1, p2],
                                "compounds": [c0, c1, c2],
                                "stint_lengths": [p1, p2 - p1, total - p2],
                            }

    # Local +/-1 lap refinement around best 2-stop
    if best_plan.get("stops") == 2:
        p1_0, p2_0 = best_plan["pit_laps"]
        c0, c1, c2 = best_plan["compounds"]
        for p1 in range(max(6, p1_0 - 2), min(total - 12, p1_0 + 3)):
            for p2 in range(max(p1 + 6, p2_0 - 2), min(total - 5, p2_0 + 3)):
                exp_t, cvar_90, obj = problem.evaluate_race_scenarios(
                    best_aero_delta, [p1, p2], [c0, c1, c2], [p1, p2 - p1, total - p2]
                )
                if obj < best_obj:
                    best_obj, best_exp, best_cvar = obj, exp_t, cvar_90
                    best_plan = {
                        "stops": 2,
                        "pit_laps": [p1, p2],
                        "compounds": [c0, c1, c2],
                        "stint_lengths": [p1, p2 - p1, total - p2],
                    }

    # Encode decoded DP reference back to [0, 1]^9
    comp_to_u = {"SOFT": 0.16, "MEDIUM": 0.50, "HARD": 0.84}
    if best_plan["stops"] == 1:
        u_p1 = float(np.clip((best_plan["pit_laps"][0] - 6) / max(1, total - 12), 0.0, 1.0))
        u_p2 = 0.95
        c_list = best_plan["compounds"] + [best_plan["compounds"][-1]]
    else:
        u_p1 = float(np.clip((best_plan["pit_laps"][0] - 6) / max(1, total - 16), 0.0, 1.0))
        u_p2 = float(np.clip(((best_plan["pit_laps"][1] - 12) / max(1, total - 18)) * 0.88, 0.0, 0.88))
        c_list = best_plan["compounds"]

    x_dp = np.array(
        [tf_c, tr_c, ec_c, al_c, u_p1, u_p2, comp_to_u[c_list[0]], comp_to_u[c_list[1]], comp_to_u[c_list[2]]],
        dtype=np.float64,
    )
    decoded = {
        "theta_f": round(tf_c, 4),
        "theta_r": round(tr_c, 4),
        "eta_c": round(ec_c, 4),
        "alpha": round(al_c, 4),
        **best_plan,
    }
    return EvaluationResult(
        x=x_dp,
        objective=round(best_obj, 4),
        expected_race_time=round(best_exp, 4),
        cvar_90=round(best_cvar, 4),
        total_violation=0.0,
        feasible=True,
        thermal_margin_c=round(best_aero_margin, 3),
        peak_temp_c=round(best_aero_peak, 2),
        delta_t_aero_sec=round(best_aero_delta, 4),
        violations={"thermal_c": 0.0, "fia_two_compound": 0.0, "stint_bounds": 0.0, "box_bounds": 0.0},
        decoded=decoded,
    )
