from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from src.optimization.constraints import OptimizationResult


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pval) in enumerate(indexed):
        adj = min(1.0, pval * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(float(running_max), 6)
    return adjusted


def aggregate_benchmark_stats(
    results_by_alg: dict[str, list[OptimizationResult]],
    dp_objective: float,
    budget: int,
) -> dict[str, Any]:
    """Compute median, IQR, DP optimality gap, anytime convergence, ECDF, and Wilcoxon+Holm p-values."""
    alg_names = list(results_by_alg.keys())

    # 1. Per-algorithm summary metrics
    summary_rows: list[dict[str, Any]] = []
    final_scores: dict[str, np.ndarray] = {}

    for alg in alg_names:
        runs = results_by_alg[alg]
        # Score each seed: feasible objective, or worst penalized value if infeasible
        objs = np.array(
            [
                r.best.objective if r.best.feasible else (r.best.objective + 50.0 * r.best.total_violation)
                for r in runs
            ],
            dtype=np.float64,
        )
        feas_mask = np.array([r.best.feasible for r in runs], dtype=bool)
        gaps = np.maximum(0.0, objs - dp_objective)
        final_scores[alg] = objs

        q25, med, q75 = np.percentile(objs, [25, 50, 75])
        gap_med = float(np.median(gaps))
        gap_iqr = float(np.percentile(gaps, 75) - np.percentile(gaps, 25))

        summary_rows.append(
            {
                "algorithm": alg,
                "n_seeds": len(runs),
                "feasibility_rate": round(float(feas_mask.mean()), 4),
                "median_objective": round(float(med), 4),
                "q25_objective": round(float(q25), 4),
                "q75_objective": round(float(q75), 4),
                "iqr_objective": round(float(q75 - q25), 4),
                "mean_objective": round(float(objs.mean()), 4),
                "median_dp_gap_sec": round(gap_med, 4),
                "iqr_dp_gap_sec": round(gap_iqr, 4),
                "median_dp_gap_pct": round(100.0 * gap_med / max(1.0, dp_objective), 4),
                "best_thermal_margin_c": round(float(np.median([r.best.thermal_margin_c for r in runs])), 2),
                "wilcoxon_p_raw": None,
                "wilcoxon_p_holm": None,
                "vs_winner_significant": False,
            }
        )

    summary_rows.sort(key=lambda row: row["median_objective"])
    winner_alg = summary_rows[0]["algorithm"]
    winner_scores = final_scores[winner_alg]

    # 2. Wilcoxon signed-rank test of every competitor vs winner + Holm-Bonferroni correction
    competitor_rows = [row for row in summary_rows if row["algorithm"] != winner_alg]
    raw_pvals: list[float] = []
    for row in competitor_rows:
        diff = final_scores[row["algorithm"]] - winner_scores
        if np.allclose(diff, 0.0):
            pval = 1.0
        else:
            try:
                _, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                pval = float(pval)
            except ValueError:
                pval = 1.0
        raw_pvals.append(pval)
        row["wilcoxon_p_raw"] = round(pval, 6)

    holm_pvals = holm_bonferroni_adjust(raw_pvals)
    for row, hp in zip(competitor_rows, holm_pvals):
        row["wilcoxon_p_holm"] = hp
        row["vs_winner_significant"] = bool(hp < 0.05)

    # Mark winner explicitly
    summary_rows[0]["wilcoxon_p_raw"] = 1.0
    summary_rows[0]["wilcoxon_p_holm"] = 1.0
    summary_rows[0]["is_winner"] = True
    for row in competitor_rows:
        row["is_winner"] = False

    # 3. Anytime convergence curves (median, q25, q75 at ~18 evaluation checkpoints)
    checkpoints = sorted(set(np.linspace(max(5, budget // 18), budget, 18, dtype=int).tolist()))
    convergence_curves: dict[str, list[dict[str, float]]] = {}
    for alg in alg_names:
        runs = results_by_alg[alg]
        pts = []
        for cp in checkpoints:
            vals = []
            for r in runs:
                idx = min(cp - 1, len(r.convergence_history) - 1)
                vals.append(r.convergence_history[idx]["best_objective"])
            arr = np.array(vals, dtype=np.float64)
            q25, med, q75 = np.percentile(arr, [25, 50, 75])
            pts.append(
                {
                    "eval": int(cp),
                    "median": round(float(med), 3),
                    "q25": round(float(q25), 3),
                    "q75": round(float(q75), 3),
                }
            )
        convergence_curves[alg] = pts

    # 4. ECDF performance profile: fraction of seeds within tau seconds of DP optimum
    taus = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 25.0, 40.0]
    ecdf_profile: list[dict[str, float]] = []
    for tau in taus:
        row_ecdf: dict[str, float] = {"tau_sec": tau}
        for alg in alg_names:
            gaps = np.maximum(0.0, final_scores[alg] - dp_objective)
            row_ecdf[alg] = round(float(np.mean(gaps <= tau)), 4)
        ecdf_profile.append(row_ecdf)

    return {
        "winner_algorithm": winner_alg,
        "summary_table": summary_rows,
        "convergence_curves": convergence_curves,
        "ecdf_profile": ecdf_profile,
    }
