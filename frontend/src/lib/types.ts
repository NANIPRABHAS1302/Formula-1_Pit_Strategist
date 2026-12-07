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
