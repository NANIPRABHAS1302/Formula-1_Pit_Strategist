from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Query

from app.schemas import ConstructorsProjectionRequest
from src.simulation.constructors_sim import (
    get_constructors_standings,
    get_development_trajectory,
    simulate_championship_monte_carlo,
)

router = APIRouter(prefix="/api/constructors", tags=["Constructors"])


@router.get("/standings")
def constructors_standings(
    season: int = Query(default=2026, ge=2023, le=2026),
    live: bool = Query(default=False),
) -> dict[str, Any]:
    standings = get_constructors_standings(season=season, try_live=live)
    return {"season": season, "team_count": len(standings), "standings": standings}


@router.post("/projection")
def constructors_projection(payload: ConstructorsProjectionRequest) -> dict[str, Any]:
    return simulate_championship_monte_carlo(
        n_sims=payload.n_sims,
        remaining_races=payload.remaining_races,
        reg_era=payload.reg_era,
        upgrade_intensity=payload.upgrade_intensity,
    )


@router.get("/development")
def constructors_development(
    reg_era: Literal["2022-2025", "2026"] = Query(default="2026"),
) -> dict[str, Any]:
    return get_development_trajectory(reg_era=reg_era)
