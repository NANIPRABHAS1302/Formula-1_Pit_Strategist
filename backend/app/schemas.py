from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class LapTimePredictRequest(BaseModel):
    circuit: str = Field(default="bahrain", description="Circuit key (e.g., bahrain, monaco, silverstone)")
    compound: Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"] = "MEDIUM"
    lap_number: int = Field(default=18, ge=1, le=80)
    total_laps: int = Field(default=57, ge=20, le=80)
    tyre_age: int = Field(default=10, ge=1, le=60)
    stint_number: int = Field(default=1, ge=1, le=5)
    gap_ahead: float = Field(default=2.2, ge=0.1, le=30.0)
    track_temp: float = Field(default=32.0, ge=10.0, le=60.0)
    air_temp: float = Field(default=24.0, ge=5.0, le=45.0)
    humidity: float = Field(default=50.0, ge=5.0, le=100.0)
    rainfall: float = Field(default=0.0, ge=0.0, le=1.0)
    constructor_pace_offset: float = Field(default=-0.15, ge=-2.0, le=3.0)
    rolling_3race_upgrade_delta: float = Field(default=-0.05, ge=-1.0, le=1.0)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"


class ShapFeatureItem(BaseModel):
    feature: str
    mean_abs_shap: float


class LapTimePredictResponse(BaseModel):
    circuit: str
    compound: str
    predicted_delta_sec: float
    predicted_lap_time_sec: float
    lightgbm_lap_time_sec: float
    xgboost_lap_time_sec: float
    tyre_deg_rate_sec_per_lap: float
    circuit_base_pace_sec: float
    shap_top_features: list[ShapFeatureItem]


class TyreDegRequest(BaseModel):
    circuit: str = "bahrain"
    compounds: list[Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]] = Field(
        default_factory=lambda: ["SOFT", "MEDIUM", "HARD"]
    )
    max_tyre_age: int = Field(default=32, ge=5, le=55)
    track_temp: float = Field(default=32.0, ge=10.0, le=60.0)
    rainfall: float = Field(default=0.0, ge=0.0, le=1.0)
    constructor_pace_offset: float = Field(default=-0.15, ge=-2.0, le=3.0)
    gap_ahead: float = Field(default=2.5, ge=0.1, le=30.0)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"


class TyreDegPoint(BaseModel):
    tyre_age: int
    predicted_lap_time_sec: float
    cumulative_deg_sec: float
    marginal_deg_sec: float


class TyreDegResponse(BaseModel):
    circuit: str
    is_street: bool
    track_temp: float
    rainfall: float
    dirty_air_penalty_sec: float
    curves: dict[str, list[TyreDegPoint]]
    shap_importance: list[ShapFeatureItem]


class SafetyCarPredictRequest(BaseModel):
    circuit: str = "monaco"
    lap_number: int = Field(default=24, ge=1, le=80)
    total_laps: int = Field(default=78, ge=20, le=80)
    rainfall: float = Field(default=0.0, ge=0.0, le=1.0)
    track_temp: float = Field(default=34.0, ge=10.0, le=60.0)
    humidity: float = Field(default=55.0, ge=5.0, le=100.0)
    close_pack_ratio: float = Field(default=0.42, ge=0.0, le=1.0)
    mean_tyre_age: float = Field(default=16.0, ge=1.0, le=50.0)
    pit_window_active: float = Field(default=0.2, ge=0.0, le=1.0)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"


class CalibrationBin(BaseModel):
    mean_predicted: float
    fraction_positive: float


class SafetyCarPredictResponse(BaseModel):
    circuit: str
    is_street: bool
    lap_sc_vsc_probability: float
    lap_sc_probability: float
    lap_vsc_probability: float
    remaining_race_sc_probability: float
    brier_score: float
    calibration_bins: list[CalibrationBin]


class StrategySimulateRequest(BaseModel):
    circuit: str = "bahrain"
    start_compound: Literal["SOFT", "MEDIUM", "HARD"] = "MEDIUM"
    grid_position: int = Field(default=5, ge=1, le=20)
    track_temp: float | None = Field(default=None, ge=10.0, le=60.0)
    rainfall_mode: Literal["dry", "mixed", "wet"] = "dry"
    sc_lap: int | None = Field(default=None, ge=2, le=78)
    vsc_lap: int | None = Field(default=None, ge=2, le=78)
    gap_ahead_init: float = Field(default=1.4, ge=0.2, le=15.0)
    constructor_pace_offset: float = Field(default=-0.15, ge=-2.0, le=3.0)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"


class WhatIfRequest(BaseModel):
    circuit: str = "singapore"
    sc_lap: int = Field(default=24, ge=2, le=76)
    start_compound: Literal["SOFT", "MEDIUM", "HARD"] = "MEDIUM"
    grid_position: int = Field(default=4, ge=1, le=20)
    track_temp: float | None = Field(default=None, ge=10.0, le=60.0)
    rainfall_mode: Literal["dry", "mixed", "wet"] = "dry"
    gap_ahead_init: float = Field(default=1.3, ge=0.2, le=15.0)
    constructor_pace_offset: float = Field(default=-0.20, ge=-2.0, le=3.0)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"


class NextRacePlannerRequest(BaseModel):
    circuit: str = "silverstone"
    grid_position: int = Field(default=6, ge=1, le=20)
    track_temp: float | None = Field(default=None, ge=10.0, le=60.0)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"
    constructor_pace_offset: float = Field(default=-0.20, ge=-2.0, le=3.0)
    n_seeds: int = Field(default=100, ge=20, le=250)


class ConstructorsProjectionRequest(BaseModel):
    n_sims: int = Field(default=600, ge=100, le=3000)
    remaining_races: int = Field(default=10, ge=1, le=24)
    reg_era: Literal["2022-2025", "2026"] = "2022-2025"
    upgrade_intensity: float = Field(default=1.0, ge=0.0, le=2.5)


class HealthResponse(BaseModel):
    status: str
    models_loaded: dict[str, bool]
    circuits_count: int
    metrics_available: bool
    metrics_summary: dict[str, Any]


class AeroLapSimRequest(BaseModel):
    circuit: str = Field(default="bahrain", description="Circuit key")
    era: Literal["2018-2025", "2022-2025", "2026"] = "2026"
    theta_f: float = Field(default=0.5, ge=0.0, le=1.0)
    theta_r: float = Field(default=0.5, ge=0.0, le=1.0)
    eta_c: float = Field(default=0.55, ge=0.0, le=1.0)
    alpha: float = Field(default=0.80, ge=0.0, le=1.0)
    ambient_temp_c: float | None = Field(default=None, ge=5.0, le=50.0)


class OptimizationRunRequest(BaseModel):
    circuit: str = "bahrain"
    era: Literal["2018-2025", "2022-2025", "2026"] = "2026"
    budget: int = Field(default=120, ge=30, le=400)
    n_seeds: int = Field(default=5, ge=1, le=30)
    algorithms: list[Literal["GA", "PSO", "ABC", "DE", "CMA-ES", "Random"]] | None = None


class VisionAnalyzeRequest(BaseModel):
    image_base64: str | None = Field(default=None, description="Base64-encoded PNG/JPEG onboard frame")
    demo_scenario: Literal[
        "clean_drs_straight",
        "2026_active_straight",
        "apex_corner",
        "braking_zone",
        "blurred_wet_spray",
        "glare_overexposed",
    ] = "clean_drs_straight"
    era: Literal["2018-2025", "2022-2025", "2026"] = "2026"
    quality_threshold: float = Field(default=0.52, ge=0.1, le=0.95)
    include_preview: bool = True


# ---------------------------------------------------------------------------
# Historical Driver Archive (1950-2026)
# ---------------------------------------------------------------------------


class StrengthAxisPoint(BaseModel):
    axis: str
    score: float = Field(ge=0.0, le=100.0)
    field_avg: float = Field(ge=0.0, le=100.0)


class DriverStrengthIndex(BaseModel):
    qualifying_pace: float = Field(ge=0.0, le=100.0)
    racecraft: float = Field(ge=0.0, le=100.0)
    consistency: float = Field(ge=0.0, le=100.0)
    peak_dominance: float = Field(ge=0.0, le=100.0)
    longevity_adaptability: float = Field(ge=0.0, le=100.0)
    overall_index: float = Field(ge=0.0, le=100.0)
    axes: list[StrengthAxisPoint]


class ConstructorLineageItem(BaseModel):
    constructor_ref: str
    constructor_name: str
    color: str
    start_year: int
    end_year: int
    years_label: str
    starts: int
    wins: int
    podiums: int
    championships: int


class CareerMilestone(BaseModel):
    year: int
    date: str
    round: int
    race_name: str
    category: Literal[
        "debut",
        "first_podium",
        "first_win",
        "transfer",
        "championship",
        "milestone",
        "final_race",
    ]
    title: str
    detail: str
    constructor_name: str


class TacticalStrategyProfile(BaseModel):
    archetype: str
    tags: list[str]
    quali_vs_race_delta: float
    summary: str
    strengths: list[str]
    strategy_notes: list[str]


class DriverSummary(BaseModel):
    driver_ref: str
    full_name: str
    forename: str
    surname: str
    code: str | None = None
    nationality: str
    permanent_number: int | None = None
    display_number: int | None = None
    first_year: int
    last_year: int
    active_years: str
    seasons_active: int
    decades: list[str]
    championships: int
    championship_years: list[int]
    wins: int
    podiums: int
    pole_positions: int
    fastest_laps: int
    total_starts: int
    avg_grid_to_finish_gain: float
    primary_constructor: str
    primary_constructor_ref: str
    primary_color: str
    constructors_driven: list[str]
    overall_index: float
    tactical_tags: list[str]


class DriverDirectoryFilters(BaseModel):
    decades: list[str]
    nationalities: list[str]
    constructors: list[str]


class DriverListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    data_source: str
    filters: DriverDirectoryFilters
    drivers: list[DriverSummary]


class DriverDossierResponse(BaseModel):
    driver_ref: str
    full_name: str
    forename: str
    surname: str
    code: str | None = None
    nationality: str
    dob: str | None = None
    url: str | None = None
    permanent_number: int | None = None
    display_number: int | None = None
    first_year: int
    last_year: int
    active_years: str
    seasons_active: int
    decades: list[str]
    championships: int
    championship_years: list[int]
    wins: int
    podiums: int
    pole_positions: int
    fastest_laps: int
    total_starts: int
    total_points: float
    avg_grid_to_finish_gain: float
    avg_qualifying_pos: float | None = None
    avg_finish_pos: float | None = None
    finish_rate_pct: float
    non_mech_finish_rate_pct: float
    primary_constructor: str
    primary_constructor_ref: str
    primary_color: str
    constructors_driven: list[str]
    constructor_refs_driven: list[str]
    strength_index: DriverStrengthIndex
    constructor_lineage: list[ConstructorLineageItem]
    career_timeline: list[CareerMilestone]
    tactical_profile: TacticalStrategyProfile
    data_source: str
