from __future__ import annotations

import numpy as np

from src.optimization.constraints import (
    EvaluationResult,
    OptimizationResult,
    deb_is_better,
    deb_sort_key,
)
from src.optimization.problem import F1Problem


def optimize(problem: F1Problem, budget: int = 180, seed: int = 42) -> OptimizationResult:
    """Real-coded Genetic Algorithm with Deb tournament selection, BLX-alpha crossover, and elitism."""
    rng = np.random.default_rng(seed)
    dim = problem.dim
    pop_size = min(max(14, budget // 8), 28)

    pop_x = rng.uniform(0.0, 1.0, size=(pop_size, dim))
    pop_res: list[EvaluationResult] = []
    history: list[dict[str, float]] = []
    evals = 0
    best: EvaluationResult | None = None

    def _record(res: EvaluationResult) -> None:
        nonlocal best, evals
        evals += 1
        if best is None or deb_is_better(res, best):
            best = res
        history.append(
            {
                "eval": float(evals),
                "best_objective": float(best.objective if best.feasible else best.objective + 25.0 * best.total_violation),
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

    def _tournament() -> EvaluationResult:
        a, b = rng.integers(0, len(pop_res), size=2)
        return pop_res[a] if deb_is_better(pop_res[a], pop_res[b]) else pop_res[b]

    while evals < budget:
        pop_res.sort(key=deb_sort_key)
        elites = pop_res[:2]
        next_pop: list[EvaluationResult] = list(elites)

        while len(next_pop) < pop_size and evals < budget:
            p1 = _tournament().x
            p2 = _tournament().x
            # BLX-alpha crossover
            alpha_blx = 0.25
            lo = np.minimum(p1, p2) - alpha_blx * np.abs(p1 - p2)
            hi = np.maximum(p1, p2) + alpha_blx * np.abs(p1 - p2)
            child = rng.uniform(lo, hi)

            # Gaussian mutation (decays lightly over budget)
            sigma = 0.14 * (1.0 - 0.55 * (evals / max(1, budget)))
            mut_mask = rng.random(dim) < 0.30
            child = np.where(mut_mask, child + rng.normal(0.0, sigma, size=dim), child)
            child = np.clip(child, 0.0, 1.0)

            res = problem.evaluate(child)
            _record(res)
            next_pop.append(res)

        pop_res = next_pop

    assert best is not None
    return OptimizationResult(
        algorithm="GA",
        seed=seed,
        budget=budget,
        evaluations_used=evals,
        best=best,
        convergence_history=history,
    )
