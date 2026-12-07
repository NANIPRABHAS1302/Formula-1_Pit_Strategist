from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from app.schemas import NextRacePlannerRequest, StrategySimulateRequest, WhatIfRequest

router = APIRouter(prefix="/api/simulate", tags=["Simulate"])


@router.post("/strategy")
def simulate_strategy(payload: StrategySimulateRequest, request: Request) -> dict[str, Any]:
    engine = request.app.state.rl_engine
    return engine.compare_strategies(**payload.model_dump())


@router.post("/what-if")
def simulate_what_if(payload: WhatIfRequest, request: Request) -> dict[str, Any]:
    engine = request.app.state.rl_engine
    return engine.run_what_if_safety_car(**payload.model_dump())


@router.post("/next-race")
def simulate_next_race(payload: NextRacePlannerRequest, request: Request) -> dict[str, Any]:
    engine = request.app.state.rl_engine
    return engine.run_next_race_planner(**payload.model_dump())
