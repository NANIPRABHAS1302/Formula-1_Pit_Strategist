from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from app.schemas import OptimizationRunRequest
from src.optimization.runner import REPORT_PATH, run_benchmark

router = APIRouter(prefix="/api/optimization", tags=["Soft Computing Optimization"])


@router.post("/run")
def optimization_run(payload: OptimizationRunRequest) -> dict[str, Any]:
    return run_benchmark(
        circuit=payload.circuit,
        era=payload.era,
        budget=payload.budget,
        n_seeds=payload.n_seeds,
        algorithms=payload.algorithms,
        save_report=False,
    )


@router.get("/benchmark")
def optimization_benchmark() -> dict[str, Any]:
    if REPORT_PATH.exists():
        try:
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return run_benchmark(circuit="bahrain", era="2026", budget=100, n_seeds=5, save_report=True)
