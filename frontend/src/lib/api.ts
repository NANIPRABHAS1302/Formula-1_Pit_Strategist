import type {
  AeroLapSimResponse,
  Compound,
  ConstructorsProjectionResponse,
  ConstructorStanding,
  DevelopmentTrajectoryResponse,
  DriverDossierResponse,
  DriverListResponse,
  DryCompound,
  HealthResponse,
  LapTimePredictResponse,
  MetricsApiResponse,
  NextRacePlannerResponse,
  OptimizationBenchmarkResponse,
  RainfallMode,
  RegEra,
  SafetyCarPredictResponse,
  StrategyComparisonResponse,
  TyreDegResponse,
  VisionAnalyzeResponse,
  VisionEvalResponse,
  WhatIfResponse,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`API ${path} failed (${res.status}): ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthResponse>("/health"),

  metrics: () => apiFetch<MetricsApiResponse>("/api/metrics"),

  predictLapTime: (body: {
    circuit: string;
    compound: Compound;
    lap_number: number;
    total_laps: number;
    tyre_age: number;
    gap_ahead: number;
    track_temp: number;
    rainfall?: number;
    constructor_pace_offset?: number;
    reg_era?: RegEra;
  }) =>
    apiFetch<LapTimePredictResponse>("/api/predict/lap-time", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  predictTyreDeg: (body: {
    circuit: string;
    compounds?: Compound[];
    max_tyre_age?: number;
    track_temp: number;
    rainfall: number;
    gap_ahead: number;
    constructor_pace_offset?: number;
    reg_era?: RegEra;
  }) =>
    apiFetch<TyreDegResponse>("/api/predict/tyre-deg", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  predictSafetyCar: (body: {
    circuit: string;
    lap_number: number;
    total_laps: number;
    rainfall: number;
    track_temp: number;
    close_pack_ratio?: number;
    reg_era?: RegEra;
  }) =>
    apiFetch<SafetyCarPredictResponse>("/api/predict/safety-car", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  simulateStrategy: (body: {
    circuit: string;
    start_compound: DryCompound;
    grid_position: number;
    track_temp?: number;
    rainfall_mode: RainfallMode;
    sc_lap?: number | null;
    gap_ahead_init: number;
    constructor_pace_offset?: number;
    reg_era: RegEra;
  }) =>
    apiFetch<StrategyComparisonResponse>("/api/simulate/strategy", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  simulateWhatIf: (body: {
    circuit: string;
    sc_lap: number;
    start_compound: DryCompound;
    grid_position: number;
    track_temp?: number;
    rainfall_mode: RainfallMode;
    gap_ahead_init: number;
    constructor_pace_offset?: number;
    reg_era: RegEra;
  }) =>
    apiFetch<WhatIfResponse>("/api/simulate/what-if", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  simulateNextRace: (body: {
    circuit: string;
    grid_position: number;
    track_temp?: number;
    reg_era: RegEra;
    constructor_pace_offset?: number;
    n_seeds?: number;
  }) =>
    apiFetch<NextRacePlannerResponse>("/api/simulate/next-race", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  constructorsStandings: (season: number = 2025) =>
    apiFetch<{ season: number; standings: ConstructorStanding[] }>(
      `/api/constructors/standings?season=${season}`
    ),

  constructorsProjection: (body: {
    n_sims: number;
    remaining_races: number;
    reg_era: RegEra;
    upgrade_intensity: number;
  }) =>
    apiFetch<ConstructorsProjectionResponse>("/api/constructors/projection", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  constructorsDevelopment: (reg_era: RegEra = "2022-2025") =>
    apiFetch<DevelopmentTrajectoryResponse>(`/api/constructors/development?reg_era=${reg_era}`),

  aeroLapSim: (body: {
    circuit: string;
    era: "2018-2025" | "2022-2025" | "2026";
    theta_f: number;
    theta_r: number;
    eta_c: number;
    alpha: number;
    ambient_temp_c?: number;
  }) =>
    apiFetch<AeroLapSimResponse>("/api/aero/lapsim", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  optimizationBenchmark: () =>
    apiFetch<OptimizationBenchmarkResponse>("/api/optimization/benchmark"),

  optimizationRun: (body: {
    circuit: string;
    era: "2018-2025" | "2022-2025" | "2026";
    budget: number;
    n_seeds: number;
  }) =>
    apiFetch<OptimizationBenchmarkResponse>("/api/optimization/run", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  visionAnalyze: (body: {
    image_base64?: string | null;
    demo_scenario?: string;
    era: "2018-2025" | "2022-2025" | "2026";
    quality_threshold?: number;
    include_preview?: boolean;
  }) =>
    apiFetch<VisionAnalyzeResponse>("/api/vision/analyze", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  visionEval: () => apiFetch<VisionEvalResponse>("/api/vision/eval"),

  drivers: (params?: {
    decade?: string;
    nationality?: string;
    constructor?: string;
    champions_only?: boolean;
    search?: string;
    sort_by?: string;
    limit?: number;
    offset?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.decade && params.decade !== "All") qs.set("decade", params.decade);
    if (params?.nationality && params.nationality !== "All") qs.set("nationality", params.nationality);
    if (params?.constructor && params.constructor !== "All") qs.set("constructor", params.constructor);
    if (params?.champions_only) qs.set("champions_only", "true");
    if (params?.search?.trim()) qs.set("search", params.search.trim());
    if (params?.sort_by) qs.set("sort_by", params.sort_by);
    if (typeof params?.limit === "number") qs.set("limit", String(params.limit));
    if (typeof params?.offset === "number") qs.set("offset", String(params.offset));
    const query = qs.toString();
    return apiFetch<DriverListResponse>(`/api/drivers${query ? `?${query}` : ""}`);
  },

  driverDossier: (driverRef: string) =>
    apiFetch<DriverDossierResponse>(`/api/drivers/${encodeURIComponent(driverRef)}`),
};
