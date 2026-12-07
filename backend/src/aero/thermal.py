from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.aero.params import AeroEraParams, get_era_params, get_track_profile
from src.aero.qss_lapsim import AIR_DENSITY, QssLapResult, run_qss_lapsim


@dataclass
class ThermalTraceResult:
    peak_temp_c: float
    mean_temp_c: float
    t_limit_c: float
    thermal_margin_c: float
    constraint_violated: bool
    violation_c: float
    ambient_temp_c: float
    temp_trace_c: np.ndarray


def integrate_pu_thermal_ode(
    qss: QssLapResult,
    eta_c: float,
    ambient_temp_c: float | None = None,
    era_params: AeroEraParams | None = None,
) -> ThermalTraceResult:
    """
    Integrate lumped Power Unit thermal ODE along the QSS speed trace:

      C_th * dT/dt = Q_gen(throttle) - h0 * (1 + gamma * eta_c) * rho * v * A_rad * (T - T_amb)

    Runs 3 periodic laps to converge to cyclic steady-state thermal equilibrium and returns the final lap trace.
    """
    ep = era_params or get_era_params(qss.era)
    profile = get_track_profile(qss.circuit)
    t_amb = float(ambient_temp_c if ambient_temp_c is not None else profile.ambient_temp_c)
    ec = float(min(1.0, max(0.0, eta_c)))

    c_th_j = ep.c_th_kj_per_c * 1000.0
    k_cool_base = ep.h0_w_per_m2_k_per_ms * (1.0 + ep.gamma_cooling * ec) * AIR_DENSITY * ep.a_rad_m2

    n = len(qss.speed_ms)
    temp = t_amb + 68.0
    final_trace = np.zeros(n, dtype=np.float64)

    for lap_idx in range(3):
        for i in range(n):
            v_eff = max(14.0, float(qss.speed_ms[i]))
            q_gen_w = (ep.q_gen_idle_kw + (ep.q_gen_full_kw - ep.q_gen_idle_kw) * float(qss.throttle[i])) * 1000.0
            dt = float(qss.dt_sec[i])
            # Sub-step for numerical accuracy
            substeps = 4
            h_dt = dt / substeps
            for _ in range(substeps):
                q_rej_w = k_cool_base * v_eff * max(0.0, temp - t_amb)
                dtemp = ((q_gen_w - q_rej_w) / c_th_j) * h_dt
                temp = float(np.clip(temp + dtemp, t_amb, 175.0))
            if lap_idx == 2:
                final_trace[i] = temp

    peak_t = float(final_trace.max())
    mean_t = float(final_trace.mean())
    margin = float(ep.t_limit_c - peak_t)
    violation = max(0.0, peak_t - ep.t_limit_c)

    return ThermalTraceResult(
        peak_temp_c=round(peak_t, 2),
        mean_temp_c=round(mean_t, 2),
        t_limit_c=ep.t_limit_c,
        thermal_margin_c=round(margin, 2),
        constraint_violated=bool(peak_t > ep.t_limit_c),
        violation_c=round(violation, 3),
        ambient_temp_c=t_amb,
        temp_trace_c=final_trace,
    )


def run_aero_thermal_simulation(
    circuit: str = "bahrain",
    era: str = "2026",
    theta_f: float = 0.5,
    theta_r: float = 0.5,
    eta_c: float = 0.5,
    alpha: float = 0.75,
    ambient_temp_c: float | None = None,
) -> dict:
    """End-to-end QSS aero + lumped thermal evaluation payload for API & optimization."""
    qss = run_qss_lapsim(
        circuit=circuit,
        era=era,
        theta_f=theta_f,
        theta_r=theta_r,
        eta_c=eta_c,
        alpha=alpha,
    )
    therm = integrate_pu_thermal_ode(qss, eta_c=eta_c, ambient_temp_c=ambient_temp_c)

    # Downsample trace cleanly to ~110 points for crisp frontend rendering
    step = max(1, len(qss.s_m) // 110)
    trace = [
        {
            "distance_m": round(float(qss.s_m[i]), 1),
            "speed_kmh": round(float(qss.speed_ms[i] * 3.6), 1),
            "temp_c": round(float(therm.temp_trace_c[i]), 2),
            "throttle": round(float(qss.throttle[i]), 2),
        }
        for i in range(0, len(qss.s_m), step)
    ]

    return {
        "circuit": qss.circuit,
        "circuit_name": qss.circuit_name,
        "era": qss.era,
        "model_framing": "Lumped aero-balance surrogate & 1-node PU thermal ODE calibrated to circuit speed traps and corner speed minima (not CFD/FEA).",
        "setup": {
            "theta_f": theta_f,
            "theta_r": theta_r,
            "eta_c": eta_c,
            "alpha": alpha,
            "ambient_temp_c": therm.ambient_temp_c,
        },
        "summary": {
            "lap_time_sec": qss.lap_time_sec,
            "ref_lap_time_sec": qss.ref_lap_time_sec,
            "delta_t_aero_sec": qss.delta_t_aero_sec,
            "speed_trap_kmh": qss.speed_trap_kmh,
            "min_corner_kmh": qss.min_corner_kmh,
            "mean_speed_kmh": qss.mean_speed_kmh,
            "cl_corner": qss.cl_corner,
            "cd_corner": qss.cd_corner,
            "cd_straight": qss.cd_straight,
            "l_over_d": qss.l_over_d,
            "front_balance_pct": qss.front_balance_pct,
            "peak_temp_c": therm.peak_temp_c,
            "mean_temp_c": therm.mean_temp_c,
            "t_limit_c": therm.t_limit_c,
            "thermal_margin_c": therm.thermal_margin_c,
            "thermal_constraint_violated": therm.constraint_violated,
            "thermal_violation_c": therm.violation_c,
        },
        "corners": qss.corners,
        "trace": trace,
    }
