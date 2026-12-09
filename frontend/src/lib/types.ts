export type Compound = "SOFT" | "MEDIUM" | "HARD" | "INTERMEDIATE" | "WET";
export type DryCompound = "SOFT" | "MEDIUM" | "HARD";
export type RegEra = "2022-2025" | "2026";
export type RainfallMode = "dry" | "mixed" | "wet";

export interface ShapFeatureItem {
  feature: string;
  mean_abs_shap: number;
}

export interface CircuitSpec {
  key: string;
  name: string;
  country: string;
  total_laps: number;
  base_lap_sec: number;
  pit_loss_sec: number;
  is_street: boolean;
  tyre_stress: number;
  sc_base_rate: number;
  overtaking_difficulty: number;
  default_track_temp: number;
}

export interface HealthResponse {
  status: string;
  models_loaded: {
    lap_time_ensemble: boolean;
    safety_car_calibrated: boolean;
    maskable_ppo_rl: boolean;
  };
  circuits_count: number;
  metrics_available: boolean;
  metrics_summary: {
    lap_time_ensemble_mae_sec: number | null;
    safety_car_brier_score: number | null;
    rl_gain_vs_1stop_sec: number | null;
  };
}

export interface MetricsReport {
  dataset?: {
    total_laps: number;
    clean_laps: number;
    seasons: number[];
    race_weekends: number;
    circuits: number;
  };
  lap_time_model?: {
    split_protocol: string;
    train_seasons?: number[];
    test_season?: number;
    train_clean_laps: number;
    test_clean_laps: number;
    train_weekends: number;
    test_weekends: number;
    lightgbm: { mae_sec: number; rmse_sec: number; r2: number; cv_groupkfold_mae_sec: number };
    xgboost: { mae_sec: number; rmse_sec: number; r2: number; cv_groupkfold_mae_sec: number };
    ensemble: { mae_sec: number; rmse_sec: number; r2: number };
  };
  safety_car_model?: {
    calibration_method: string;
    brier_score: number;
    baseline_brier_score: number;
    brier_skill_score: number;
    log_loss: number;
    roc_auc: number;
    test_positive_rate: number;
    train_race_laps: number;
    test_race_laps: number;
  };
  rl_benchmark?: {
    eval_seeds: number;
    total_timesteps: number;
    ppo_mean_race_time_sec: number;
    fixed_1stop_mean_race_time_sec: number;
    fixed_2stop_mean_race_time_sec: number;
    dp_optimal_mean_race_time_sec: number;
    ppo_gain_vs_1stop_sec: number;
    ppo_gain_vs_2stop_sec: number;
    ppo_gap_to_dp_sec: number;
    ppo_win_rate_vs_1stop: number;
    ppo_win_rate_vs_2stop: number;
    ppo_win_rate_vs_best_fixed: number;
    two_compound_compliance_rate: number;
  };
  updated_at_utc?: string;
}

export interface MetricsApiResponse {
  metrics: MetricsReport;
  circuits: CircuitSpec[];
  shap_importance: ShapFeatureItem[];
}

export interface LapTimePredictResponse {
  circuit: string;
  compound: Compound;
  predicted_delta_sec: number;
  predicted_lap_time_sec: number;
  lightgbm_lap_time_sec: number;
  xgboost_lap_time_sec: number;
  tyre_deg_rate_sec_per_lap: number;
  circuit_base_pace_sec: number;
  shap_top_features: ShapFeatureItem[];
}

export interface TyreDegPoint {
  tyre_age: number;
  predicted_lap_time_sec: number;
  cumulative_deg_sec: number;
  marginal_deg_sec: number;
}

export interface TyreDegResponse {
  circuit: string;
  is_street: boolean;
  track_temp: number;
  rainfall: number;
  dirty_air_penalty_sec: number;
  curves: Record<string, TyreDegPoint[]>;
  shap_importance: ShapFeatureItem[];
}

export interface SafetyCarPredictResponse {
  circuit: string;
  is_street: boolean;
  lap_sc_vsc_probability: number;
  lap_sc_probability: number;
  lap_vsc_probability: number;
  remaining_race_sc_probability: number;
  brier_score: number;
  calibration_bins: { mean_predicted: number; fraction_positive: number }[];
}

export interface StintSegment {
  compound: Compound;
  start_lap: number;
  end_lap: number;
}

export interface LapTracePoint {
  lap: number;
  compound: Compound;
  tyre_age: number;
  lap_time_sec: number;
  cumulative_time_sec: number;
  pitted: boolean;
  pit_loss_sec: number;
  safety_car: boolean;
  vsc: boolean;
  rainfall: number;
  gap_ahead: number;
}

export interface StrategyResult {
  strategy_name: string;
  policy_source?: string;
  plan_label?: string;
  total_time_sec: number;
  stops_made: number;
  pit_laps: number[];
  stints: StintSegment[];
  compounds_used: string[];
  two_compound_valid: boolean;
  delta_vs_best_fixed_sec: number;
  expected_finish_position: number;
  lap_history: LapTracePoint[];
}

export interface StrategyComparisonResponse {
  circuit: string;
  circuit_name: string;
  total_laps: number;
  is_street: boolean;
  pit_loss_sec: number;
  reg_era: RegEra;
  recommended_strategy: string;
  rl_vs_fixed_1stop_gain_sec: number;
  rl_vs_fixed_2stop_gain_sec: number;
  rl_gap_to_dp_sec: number;
  strategies: StrategyResult[];
}

export interface WhatIfResponse {
  circuit: string;
  circuit_name: string;
  sc_lap: number;
  total_laps: number;
  recommended_call: "BOX_UNDER_SC" | "STAY_OUT";
  box_under_sc_compound: string;
  estimated_sc_pit_advantage_sec: number;
  sc_pit_loss_sec: number;
  green_pit_loss_sec: number;
  sc_scenario: StrategyComparisonResponse;
  green_baseline: StrategyComparisonResponse;
}

export interface PlannerStrategyCard {
  strategy_name: string;
  start_compound: DryCompound;
  avg_stops: number;
  mean_race_time_sec: number;
  p10_race_time_sec: number;
  p90_race_time_sec: number;
  stints_preview: StintSegment[];
  expected_finish_position: number;
  podium_probability: number;
  points_probability: number;
  win_probability: number;
  finish_distribution: { position: number; probability: number }[];
}

export interface NextRacePlannerResponse {
  circuit: string;
  circuit_name: string;
  country: string;
  total_laps: number;
  is_street: boolean;
  grid_position: number;
  track_temp: number;
  reg_era: RegEra;
  n_seeds: number;
  sc_probability_circuit: number;
  expected_finish_position: number;
  podium_probability: number;
  points_probability: number;
  top_strategies: PlannerStrategyCard[];
}

export interface ConstructorStanding {
  position: number;
  constructor: string;
  chassis: string;
  power_unit: string;
  works_or_customer: "Works" | "Customer";
  engine_supplier: string;
  team_color: string;
  drivers: string[];
  current_points: number;
  wins: number;
  base_pace_offset: number;
  reliability_dnf_rate: number;
  avg_pit_stop_sec: number;
  upgrade_pace_delta: number;
  fia_aero_atr_pct: number;
}

export interface ConstructorProjectionItem {
  constructor: string;
  team_color: string;
  chassis: string;
  power_unit: string;
  works_or_customer: string;
  fia_aero_atr_pct: number;
  current_points: number;
  expected_final_points: number;
  p10_points: number;
  p50_points: number;
  p90_points: number;
  championship_win_prob: number;
  top3_prob: number;
  expected_additional_wins: number;
  avg_pit_stop_sec: number;
  reliability_dnf_rate: number;
}

export interface DriverProjectionItem {
  driver: string;
  constructor: string;
  team_color: string;
  expected_points_remaining: number;
  expected_avg_finish: number;
  podium_rate: number;
}

export interface ConstructorsProjectionResponse {
  reg_era: RegEra;
  n_sims: number;
  remaining_races: number;
  constructors: ConstructorProjectionItem[];
  drivers: DriverProjectionItem[];
}

export interface DevelopmentTrajectoryResponse {
  reg_era: RegEra;
  rounds: number[];
  teams: {
    constructor: string;
    team_color: string;
    chassis: string;
    power_unit: string;
    works_or_customer: string;
    fia_aero_atr_pct: number;
    season_upgrade_gain_sec: number;
    series: {
      round: number;
      pace_offset_sec: number;
      rolling_3race_upgrade_delta: number;
    }[];
  }[];
}

export interface AeroLapSimResponse {
  circuit: string;
  circuit_name: string;
  era: string;
  model_framing: string;
  setup: {
    theta_f: number;
    theta_r: number;
    eta_c: number;
    alpha: number;
    ambient_temp_c: number;
  };
  summary: {
    lap_time_sec: number;
    ref_lap_time_sec: number;
    delta_t_aero_sec: number;
    speed_trap_kmh: number;
    min_corner_kmh: number;
    mean_speed_kmh: number;
    cl_corner: number;
    cd_corner: number;
    cd_straight: number;
    l_over_d: number;
    front_balance_pct: number;
    peak_temp_c: number;
    mean_temp_c: number;
    t_limit_c: number;
    thermal_margin_c: number;
    thermal_constraint_violated: boolean;
    thermal_violation_c: number;
  };
  corners: { name: string; s_mid_m: number; radius_m: number }[];
  trace: { distance_m: number; speed_kmh: number; temp_c: number; throttle: number }[];
  available_circuits?: { key: string; name: string; length_m: number; ambient_temp_c: number }[];
}

export interface OptimizationSummaryRow {
  algorithm: string;
  n_seeds: number;
  feasibility_rate: number;
  median_objective: number;
  q25_objective: number;
  q75_objective: number;
  iqr_objective: number;
  mean_objective: number;
  median_dp_gap_sec: number;
  iqr_dp_gap_sec: number;
  median_dp_gap_pct: number;
  best_thermal_margin_c: number;
  wilcoxon_p_raw: number;
  wilcoxon_p_holm: number;
  vs_winner_significant: boolean;
  is_winner: boolean;
}

export interface OptimizationBenchmarkResponse {
  circuit: string;
  circuit_name: string;
  era: string;
  budget: number;
  n_seeds: number;
  crn_scenarios: number;
  lambda_cvar: number;
  protocol: string;
  winner_algorithm: string;
  dp_reference: {
    objective: number;
    expected_race_time: number;
    cvar_90: number;
    thermal_margin_c: number;
    peak_temp_c: number;
    delta_t_aero_sec: number;
    decoded: Record<string, unknown>;
  };
  best_metaheuristic_solution: {
    algorithm: string;
    seed: number;
    objective: number;
    dp_gap_sec: number;
    feasible: boolean;
    thermal_margin_c: number;
    decoded: Record<string, unknown>;
  };
  summary_table: OptimizationSummaryRow[];
  convergence_curves: Record<string, { eval: number; median: number; q25: number; q75: number }[]>;
  ecdf_profile: Record<string, number>[];
  pareto_front: {
    min_margin_constraint_c: number;
    thermal_margin_c: number;
    peak_temp_c: number;
    objective_sec: number;
    expected_race_time_sec: number;
    eta_c: number;
    stops: number;
  }[];
  updated_at_utc?: string;
}

export interface VisionAnalyzeResponse {
  era: string;
  quality: {
    laplacian_variance: number;
    blur_score: number;
    fft_streak_score: number;
    exposure_over_ratio: number;
    exposure_under_ratio: number;
    contrast_std: number;
    occlusion_spray_score: number;
    quality_score: number;
    failure_modes: string[];
  };
  abstain: boolean;
  abstain_reason: string | null;
  failure_modes: string[];
  wing_state: {
    era: string;
    state: string;
    confidence: number;
    slot_gap_ratio: number;
    note?: string;
  };
  line_curvature: {
    scale_unknown: boolean;
    units: string;
    kappa_norm_mean: number | null;
    kappa_norm_std: number | null;
    ci95_low: number | null;
    ci95_high: number | null;
    turn_direction: string;
    edges_detected: number;
    note?: string;
  };
  corner_phase: {
    phase: string;
    confidence: number;
    probabilities: Record<string, number>;
    flow_expansion: number;
    flow_lateral_yaw: number;
  };
  uncertainty: {
    scale_unknown: boolean;
    kappa_norm_std: number | null;
    kappa_ci95: [number | null, number | null];
    phase_confidence: number;
    wing_confidence: number;
  };
  unobservables: { quantity: string; reason: string }[];
  frame_preview_b64?: string;
  input_meta?: Record<string, unknown>;
}

export interface VisionEvalResponse {
  n_samples: number;
  quality_threshold: number;
  coverage_at_threshold: number;
  abstention_rate: number;
  overall_image_accuracy: number;
  selective_accuracy_accepted: number;
  risk_reduction_via_abstention: number;
  risk_coverage_curve: {
    coverage: number;
    selective_risk: number;
    selective_accuracy: number;
    quality_threshold: number;
  }[];
  ablation_table: {
    telemetry_dropout_pct: number;
    image_only_accuracy: number;
    telemetry_only_accuracy: number;
    late_fusion_accuracy: number;
    fusion_gain_over_telemetry: number;
  }[];
  failure_mode_counts: Record<string, number>;
  unobservables: { quantity: string; reason: string }[];
  honest_limitations: string[];
}

export interface StrengthAxisPoint {
  axis: string;
  score: number;
  field_avg: number;
}

export interface DriverStrengthIndex {
  qualifying_pace: number;
  racecraft: number;
  consistency: number;
  peak_dominance: number;
  longevity_adaptability: number;
  overall_index: number;
  axes: StrengthAxisPoint[];
}

export interface ConstructorLineageItem {
  constructor_ref: string;
  constructor_name: string;
  color: string;
  start_year: number;
  end_year: number;
  years_label: string;
  starts: number;
  wins: number;
  podiums: number;
  championships: number;
}

export type CareerMilestoneCategory =
  | "debut"
  | "first_podium"
  | "first_win"
  | "transfer"
  | "championship"
  | "milestone"
  | "final_race";

export interface CareerMilestone {
  year: number;
  date: string;
  round: number;
  race_name: string;
  category: CareerMilestoneCategory;
  title: string;
  detail: string;
  constructor_name: string;
}

export interface TacticalStrategyProfile {
  archetype: string;
  tags: string[];
  quali_vs_race_delta: number;
  summary: string;
  strengths: string[];
  strategy_notes: string[];
}

export interface DriverSummary {
  driver_ref: string;
  full_name: string;
  forename: string;
  surname: string;
  code: string | null;
  nationality: string;
  permanent_number: number | null;
  display_number: number | null;
  first_year: number;
  last_year: number;
  active_years: string;
  seasons_active: number;
  decades: string[];
  championships: number;
  championship_years: number[];
  wins: number;
  podiums: number;
  pole_positions: number;
  fastest_laps: number;
  total_starts: number;
  avg_grid_to_finish_gain: number;
  primary_constructor: string;
  primary_constructor_ref: string;
  primary_color: string;
  constructors_driven: string[];
  overall_index: number;
  tactical_tags: string[];
}

export interface DriverDirectoryFilters {
  decades: string[];
  nationalities: string[];
  constructors: string[];
}

export interface DriverListResponse {
  total: number;
  limit: number;
  offset: number;
  data_source: string;
  filters: DriverDirectoryFilters;
  drivers: DriverSummary[];
}

export interface DriverDossierResponse {
  driver_ref: string;
  full_name: string;
  forename: string;
  surname: string;
  code: string | null;
  nationality: string;
  dob: string | null;
  url: string | null;
  permanent_number: number | null;
  display_number: number | null;
  first_year: number;
  last_year: number;
  active_years: string;
  seasons_active: number;
  decades: string[];
  championships: number;
  championship_years: number[];
  wins: number;
  podiums: number;
  pole_positions: number;
  fastest_laps: number;
  total_starts: number;
  total_points: number;
  avg_grid_to_finish_gain: number;
  avg_qualifying_pos: number | null;
  avg_finish_pos: number | null;
  finish_rate_pct: number;
  non_mech_finish_rate_pct: number;
  primary_constructor: string;
  primary_constructor_ref: string;
  primary_color: string;
  constructors_driven: string[];
  constructor_refs_driven: string[];
  strength_index: DriverStrengthIndex;
  constructor_lineage: ConstructorLineageItem[];
  career_timeline: CareerMilestone[];
  tactical_profile: TacticalStrategyProfile;
  data_source: string;
}
