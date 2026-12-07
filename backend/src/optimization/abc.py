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
    """Artificial Bee Colony (employed, Deb-ranked onlooker, and scout phases)."""
    rng = np.random.default_rng(seed)
    dim = problem.dim
    n_food = min(max(10, budget // 12), 18)
    limit = max(6, n_food)

    sources_x = rng.uniform(0.0, 1.0, size=(n_food, dim))
    sources_res: list[EvaluationResult] = []
    trials = np.zeros(n_food, dtype=np.int32)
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

    for i in range(n_food):
        if evals >= budget:
            break
        res = problem.evaluate(sources_x[i])
        sources_res.append(res)
        _record(res)

    def _mutate_source(idx: int) -> np.ndarray:
        partner = idx
        while partner == idx:
            partner = int(rng.integers(0, len(sources_res)))
        cand = sources_res[idx].x.copy()
        j = int(rng.integers(0, dim))
        phi = rng.uniform(-1.0, 1.0)
        cand[j] = np.clip(cand[j] + phi * (cand[j] - sources_res[partner].x[j]), 0.0, 1.0)
        # Occasional second dimension perturbation for faster coupling between aero & pits
        if rng.random() < 0.35:
            j2 = int(rng.integers(0, dim))
            cand[j2] = np.clip(cand[j2] + rng.uniform(-0.8, 0.8) * (cand[j2] - sources_res[partner].x[j2]), 0.0, 1.0)
        return cand

    while evals < budget:
        # 1. Employed bee phase
        for i in range(len(sources_res)):
            if evals >= budget:
                break
            cand_x = _mutate_source(i)
            cand_res = problem.evaluate(cand_x)
            _record(cand_res)
            if deb_is_better(cand_res, sources_res[i]):
                sources_res[i] = cand_res
                trials[i] = 0
            else:
                trials[i] += 1

        # 2. Onlooker bee phase (rank-based selection probabilities respecting Deb order)
        order = sorted(range(len(sources_res)), key=lambda idx: deb_sort_key(sources_res[idx]))
        ranks = np.empty(len(sources_res), dtype=np.float64)
        for rank_pos, idx in enumerate(order):
            ranks[idx] = len(sources_res) - rank_pos
        probs = ranks / ranks.sum()

        for _ in range(len(sources_res)):
            if evals >= budget:
                break
            chosen = int(rng.choice(len(sources_res), p=probs))
            cand_x = _mutate_source(chosen)
            cand_res = problem.evaluate(cand_x)
            _record(cand_res)
            if deb_is_better(cand_res, sources_res[chosen]):
                sources_res[chosen] = cand_res
                trials[chosen] = 0
            else:
                trials[chosen] += 1

        # 3. Scout bee phase
        for i in range(len(sources_res)):
            if trials[i] >= limit and evals < budget:
                scout_x = rng.uniform(0.0, 1.0, size=dim)
                scout_res = problem.evaluate(scout_x)
                _record(scout_res)
                sources_res[i] = scout_res
                trials[i] = 0

    assert best is not None
    return OptimizationResult(
        algorithm="ABC",
        seed=seed,
        budget=budget,
        evaluations_used=evals,
        best=best,
        convergence_history=history,
    )
