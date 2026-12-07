from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from src.optimization import abc, ga, pso
from src.optimization.baselines import (
    compute_dp_ground_truth,
    optimize_cmaes,
    optimize_de,
    optimize_random,
)
from src.optimization.constraints import EvaluationResult, OptimizationResult, deb_is_better
from src.optimization.problem import F1Problem
from src.optimization.stats import holm_bonferroni_adjust


def test_deb_feasibility_rules() -> None:
    feas_slow = EvaluationResult(
        x=np.zeros(9), objective=5300.0, expected_race_time=5300.0, cvar_90=5310.0,
        total_violation=0.0, feasible=True, thermal_margin_c=4.0, peak_temp_c=112.0, delta_t_aero_sec=0.0,
    )
    infeas_fast = EvaluationResult(
        x=np.zeros(9), objective=5200.0, expected_race_time=5200.0, cvar_90=5210.0,
        total_violation=3.5, feasible=False, thermal_margin_c=-3.5, peak_temp_c=119.5, delta_t_aero_sec=-0.4,
    )
    infeas_worse = EvaluationResult(
        x=np.zeros(9), objective=5180.0, expected_race_time=5180.0, cvar_90=5190.0,
        total_violation=12.0, feasible=False, thermal_margin_c=-12.0, peak_temp_c=128.0, delta_t_aero_sec=-0.5,
    )

    assert deb_is_better(feas_slow, infeas_fast) is True
    assert deb_is_better(infeas_fast, feas_slow) is False
    assert deb_is_better(infeas_fast, infeas_worse) is True


def test_all_five_metaheuristics_and_dp_gap_non_negative() -> None:
    problem = F1Problem(circuit="bahrain", era="2026", n_scenarios=8, crn_seed=99, qss_nodes=50)
    dp_ref = compute_dp_ground_truth(problem)
    assert dp_ref.feasible is True

    optimizers = [
        ("GA", ga.optimize),
        ("PSO", pso.optimize),
        ("ABC", abc.optimize),
        ("DE", optimize_de),
        ("CMA-ES", optimize_cmaes),
        ("Random", optimize_random),
    ]

    budget = 60
    for name, fn in optimizers:
        res = fn(problem, budget, 7)
        assert isinstance(res, OptimizationResult)
        assert res.algorithm == name
        assert res.evaluations_used <= budget
        assert len(res.convergence_history) > 0
        if res.best.feasible:
            dp_gap = res.best.objective - dp_ref.objective
            assert dp_gap >= -0.25, f"{name} beat DP reference unexpectedly: gap={dp_gap}"


def test_holm_adjustment_and_optimization_api() -> None:
    adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.5])
    assert len(adj) == 4
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert adj[0] <= adj[1] <= adj[2] <= adj[3]

    with TestClient(app) as client:
        r_run = client.post(
            "/api/optimization/run",
            json={"circuit": "bahrain", "era": "2026", "budget": 45, "n_seeds": 2, "algorithms": ["GA", "DE"]},
        )
        assert r_run.status_code == 200
        body = r_run.json()
        assert "dp_reference" in body
        assert len(body["summary_table"]) == 2
        assert len(body["pareto_front"]) >= 3

        r_bench = client.get("/api/optimization/benchmark")
        assert r_bench.status_code == 200
        assert "winner_algorithm" in r_bench.json()
