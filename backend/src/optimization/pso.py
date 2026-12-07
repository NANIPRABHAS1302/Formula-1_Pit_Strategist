from __future__ import annotations

import numpy as np

from src.optimization.constraints import (
    EvaluationResult,
    OptimizationResult,
    deb_is_better,
)
from src.optimization.problem import F1Problem


def optimize(problem: F1Problem, budget: int = 180, seed: int = 42) -> OptimizationResult:
    """Particle Swarm Optimization with linearly annealed inertia and Deb feasibility updates."""
    rng = np.random.default_rng(seed)
    dim = problem.dim
    swarm_size = min(max(12, budget // 9), 24)

    pos = rng.uniform(0.0, 1.0, size=(swarm_size, dim))
    vel = rng.uniform(-0.15, 0.15, size=(swarm_size, dim))

    pbest_res: list[EvaluationResult] = []
    gbest_res: EvaluationResult | None = None
    history: list[dict[str, float]] = []
    evals = 0

    def _record(res: EvaluationResult) -> None:
        nonlocal gbest_res, evals
        evals += 1
        if gbest_res is None or deb_is_better(res, gbest_res):
            gbest_res = res
        history.append(
            {
                "eval": float(evals),
                "best_objective": float(
                    gbest_res.objective if gbest_res.feasible else gbest_res.objective + 25.0 * gbest_res.total_violation
                ),
                "best_feasible_objective": float(gbest_res.objective) if gbest_res.feasible else float("nan"),
                "feasible": 1.0 if gbest_res.feasible else 0.0,
            }
        )

    for i in range(swarm_size):
        if evals >= budget:
            break
        res = problem.evaluate(pos[i])
        pbest_res.append(res)
        _record(res)

    c1, c2 = 1.5, 1.5
    while evals < budget:
        progress = evals / max(1, budget)
        w = 0.72 - 0.34 * progress
        assert gbest_res is not None
        gbest_x = gbest_res.x

        for i in range(len(pbest_res)):
            if evals >= budget:
                break
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            vel[i] = w * vel[i] + c1 * r1 * (pbest_res[i].x - pos[i]) + c2 * r2 * (gbest_x - pos[i])
            vel[i] = np.clip(vel[i], -0.35, 0.35)
            pos[i] = np.clip(pos[i] + vel[i], 0.0, 1.0)

            res = problem.evaluate(pos[i])
            if deb_is_better(res, pbest_res[i]):
                pbest_res[i] = res
            _record(res)

    assert gbest_res is not None
    return OptimizationResult(
        algorithm="PSO",
        seed=seed,
        budget=budget,
        evaluations_used=evals,
        best=gbest_res,
        convergence_history=history,
    )
