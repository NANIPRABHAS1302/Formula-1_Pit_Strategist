from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EvaluationResult:
    x: np.ndarray
    objective: float
    expected_race_time: float
    cvar_90: float
    total_violation: float
    feasible: bool
    thermal_margin_c: float
    peak_temp_c: float
    delta_t_aero_sec: float
    violations: dict[str, float] = field(default_factory=dict)
    decoded: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    algorithm: str
    seed: int
    budget: int
    evaluations_used: int
    best: EvaluationResult
    convergence_history: list[dict[str, float]]


def compute_constraint_violations(
    x: np.ndarray,
    peak_temp_c: float,
    t_limit_c: float,
    compounds_used: list[str],
    stint_lengths: list[int],
    min_thermal_margin_c: float = 0.0,
    min_stint_laps: int = 6,
) -> tuple[float, dict[str, float]]:
    """
    Evaluate Deb constraint violations:
      g1: thermal limit max_t T(t) <= T_lim - min_thermal_margin_c
      g2: FIA 2-compound rule (>= 2 distinct dry compounds)
      g3: stint length bounds (each stint >= min_stint_laps)
      g4: box bounds x in [0, 1]^d
    """
    effective_limit = t_limit_c - min_thermal_margin_c
    v_thermal = max(0.0, peak_temp_c - effective_limit)

    distinct_dry = {c for c in compounds_used if c in {"SOFT", "MEDIUM", "HARD"}}
    v_two_comp = 0.0 if len(distinct_dry) >= 2 else 10.0

    v_stints = float(sum(max(0, min_stint_laps - length) for length in stint_lengths))

    x_arr = np.asarray(x, dtype=np.float64)
    v_box = float(np.sum(np.maximum(0.0, -x_arr)) + np.sum(np.maximum(0.0, x_arr - 1.0)))

    violations = {
        "thermal_c": round(v_thermal, 4),
        "fia_two_compound": round(v_two_comp, 4),
        "stint_bounds": round(v_stints, 4),
        "box_bounds": round(v_box, 4),
    }
    total = v_thermal + v_two_comp + v_stints + v_box
    return float(total), violations


def deb_is_better(candidate: EvaluationResult, incumbent: EvaluationResult) -> bool:
    """
    Deb's parameter-free feasibility rules:
      1. Any feasible solution beats any infeasible solution.
      2. Between two feasible solutions, lower objective wins.
      3. Between two infeasible solutions, lower total constraint violation wins.
    """
    if candidate.feasible and not incumbent.feasible:
        return True
    if not candidate.feasible and incumbent.feasible:
        return False
    if candidate.feasible and incumbent.feasible:
        return candidate.objective < incumbent.objective
    if abs(candidate.total_violation - incumbent.total_violation) > 1e-12:
        return candidate.total_violation < incumbent.total_violation
    return candidate.objective < incumbent.objective


def deb_sort_key(res: EvaluationResult) -> tuple[int, float, float]:
    return (0 if res.feasible else 1, res.total_violation, res.objective)


def deb_scalar_score(res: EvaluationResult, worst_feasible_obj: float = 1e5) -> float:
    """Deb-consistent monotone scalar for rank-based engines (e.g., CMA-ES)."""
    if res.feasible:
        return res.objective
    return worst_feasible_obj + 100.0 * res.total_violation + 0.001 * res.objective
