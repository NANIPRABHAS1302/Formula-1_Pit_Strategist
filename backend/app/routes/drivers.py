from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.schemas import DriverDossierResponse, DriverListResponse
from src.data.driver_archive import get_driver_dossier, query_drivers

router = APIRouter(prefix="/api/drivers", tags=["Drivers"])


@router.get("", response_model=DriverListResponse)
def list_drivers(
    decade: str | None = Query(default=None, description="Era decade filter (e.g. 1950s-2020s)"),
    nationality: str | None = Query(default=None, description="Driver nationality filter"),
    constructor: str | None = Query(default=None, description="Constructor name or ref filter"),
    champions_only: bool = Query(default=False, description="Only return World Champions"),
    search: str | None = Query(default=None, description="Search by name, code, nationality, or team"),
    sort_by: str = Query(
        default="legacy",
        description="Sort order: legacy, wins, championships, starts, recent, name",
    ),
    limit: int = Query(default=48, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> DriverListResponse:
    result = query_drivers(
        decade=decade,
        nationality=nationality,
        constructor=constructor,
        champions_only=champions_only,
        search=search,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
    )
    return DriverListResponse.model_validate(result)


@router.get("/{driver_ref}", response_model=DriverDossierResponse)
def driver_dossier(driver_ref: str) -> DriverDossierResponse:
    dossier = get_driver_dossier(driver_ref)
    if dossier is None:
        raise HTTPException(status_code=404, detail=f"Driver '{driver_ref}' not found in 1950-2026 archive.")
    return DriverDossierResponse.model_validate(dossier)
