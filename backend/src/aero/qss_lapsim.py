from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.aero.params import (
    AeroEraParams,
    CircuitTrackProfile,
    discretize_track,
    get_era_params,
    get_track_profile,
)
from src.aero.polar import evaluate_polar

AIR_DENSITY = 1.225  # kg/m^3
GRAVITY = 9.81


@dataclass
class QssLapResult:
    circuit: str
    circuit_name: str
    era: str
    lap_time_sec: float
    ref_lap_time_sec: float
    delta_t_aero_sec: float
    speed_trap_kmh: float
    min_corner_kmh: float
    mean_speed_kmh: float
    cl_corner: float
    cd_corner: float
    cd_straight: float
    l_over_d: float
    front_balance_pct: float
    s_m: np.ndarray
    speed_ms: np.ndarray
    throttle: np.ndarray
    dt_sec: np.ndarray
    corners: list[dict[str, Any]]


def _solve_qss_speed_profile(
    theta_f: float,
    theta_r: float,
    eta_c: float,
    alpha: float,
    era_params: AeroEraParams,
    track: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, float]:
    s_m = track["s_m"]
    kappa = track["kappa"]
    in_drs = track["in_drs"]
    in_straight = track["in_straight"]
    n = len(s_m)
    ds = float(s_m[1] - s_m[0])

    # Evaluate corner vs straight aero polars
    corner_pol = evaluate_polar(theta_f, theta_r, eta_c, alpha, era_params, in_drs_zone=False, in_straight=False)
    straight_pol = evaluate_polar(theta_f, theta_r, eta_c, alpha, era_params, in_drs_zone=True, in_straight=True)
    non_drs_straight_pol = evaluate_polar(
        theta_f, theta_r, eta_c, alpha, era_params, in_drs_zone=False, in_straight=True
    )

    # Aero balance penalty on effective lateral grip when front/rear balance drifts far from 44%
    bal_dev = abs(corner_pol.front_balance_pct - 44.0) / 100.0
    mu_lat_eff = era_params.mu_lat * max(0.88, 1.0 - 0.55 * bal_dev)

    cl_arr = np.full(n, corner_pol.cl, dtype=np.float64)
    cd_arr = np.full(n, corner_pol.cd, dtype=np.float64)
    for i in range(n):
        if in_drs[i]:
            cl_arr[i] = straight_pol.cl
            cd_arr[i] = straight_pol.cd
        elif in_straight[i]:
            cl_arr[i] = non_drs_straight_pol.cl
            cd_arr[i] = non_drs_straight_pol.cd

    m = era_params.mass_kg
    p_w = era_params.power_kw * 1000.0
    area = era_params.frontal_area_m2
    q_aero = 0.5 * AIR_DENSITY * area

    # Power-limited top speed at each node: P = F_D * v => v_max = (P / (q_aero * cd))^(1/3)
    v_power_max = np.cbrt(p_w / np.maximum(q_aero * cd_arr, 1e-4))

    # 1. Grip-limited corner speed: m*v^2*kappa = mu_lat * (m*g + q_aero*CL*v^2)
    v_lim = v_power_max.copy()
    for i in range(n):
        k = kappa[i]
        if k > 1e-4:
            denom = m * k - q_aero * cl_arr[i] * mu_lat_eff
            if denom > 1e-3:
                v_c = np.sqrt((mu_lat_eff * m * GRAVITY) / denom)
                v_lim[i] = min(v_power_max[i], v_c)

    # 2. Forward acceleration pass (two wraps for periodic start/finish speed continuity)
    v_fwd = v_lim.copy()
    v_fwd[0] = min(v_lim[0], v_lim[-1])
    for _ in range(2):
        v_fwd[0] = min(v_lim[0], v_fwd[-1])
        for i in range(n - 1):
            v = max(12.0, v_fwd[i])
            f_down = q_aero * cl_arr[i] * (v**2)
            f_drag = q_aero * cd_arr[i] * (v**2)
            f_trac = era_params.mu_long * (m * GRAVITY + f_down)
            f_eng = p_w / v
            a_acc = max(0.0, (min(f_trac, f_eng) - f_drag) / m)
            v_next = np.sqrt(max(100.0, v**2 + 2.0 * a_acc * ds))
            v_fwd[i + 1] = min(v_lim[i + 1], v_next)

    # 3. Backward braking pass (two wraps for periodic braking into T1)
    v_prof = v_fwd.copy()
    for _ in range(2):
        v_prof[-1] = min(v_prof[-1], v_prof[0])
        for i in range(n - 2, -1, -1):
            v = max(12.0, v_prof[i + 1])
            f_down = q_aero * cl_arr[i + 1] * (v**2)
            f_drag = q_aero * cd_arr[i + 1] * (v**2)
            a_brk = (era_params.mu_brake * (m * GRAVITY + f_down) + f_drag) / m
            v_prev = np.sqrt(max(100.0, v**2 + 2.0 * a_brk * ds))
            v_prof[i] = min(v_prof[i], v_prev)

    # Compute segment times & throttle fraction (for thermal heat generation)
    v_mid = np.maximum(10.0, 0.5 * (v_prof[:-1] + v_prof[1:]))
    dt = np.zeros(n, dtype=np.float64)
    dt[:-1] = ds / v_mid
    dt[-1] = ds / max(10.0, v_prof[-1])

    dv = np.diff(v_prof, append=v_prof[0])
    throttle = np.where(dv >= -0.35, 1.0, 0.15)
    throttle = np.where(kappa > 0.018, np.minimum(throttle, 0.45), throttle)

    return (
        v_prof,
        throttle,
        dt,
        corner_pol.cl,
        corner_pol.cd,
        straight_pol.cd,
        corner_pol.l_over_d,
        corner_pol.front_balance_pct,
    )


def run_qss_lapsim(
    circuit: str = "bahrain",
    era: str = "2026",
    theta_f: float = 0.5,
    theta_r: float = 0.5,
    eta_c: float = 0.5,
    alpha: float = 0.75,
    n_nodes: int = 220,
) -> QssLapResult:
    """Run quasi-steady-state lap simulation and compare against nominal setup baseline."""
    profile: CircuitTrackProfile = get_track_profile(circuit)
    era_params = get_era_params(era)
    track = discretize_track(profile, n_nodes=n_nodes)

    v_prof, throttle, dt, cl_c, cd_c, cd_s, lod, f_bal = _solve_qss_speed_profile(
        theta_f, theta_r, eta_c, alpha, era_params, track
    )
    _, _, dt_ref, *_ = _solve_qss_speed_profile(0.5, 0.5, 0.5, 0.7, era_params, track)

    lap_time = float(dt.sum())
    ref_time = float(dt_ref.sum())

    corners_out = [
        {
            "name": c.name,
            "s_mid_m": round(0.5 * (c.s_start_frac + c.s_end_frac) * profile.length_m, 1),
            "radius_m": c.radius_m,
        }
        for c in profile.corners
    ]

    return QssLapResult(
        circuit=profile.key,
        circuit_name=profile.name,
        era=era_params.era,
        lap_time_sec=round(lap_time, 3),
        ref_lap_time_sec=round(ref_time, 3),
        delta_t_aero_sec=round(lap_time - ref_time, 4),
        speed_trap_kmh=round(float(v_prof.max() * 3.6), 1),
        min_corner_kmh=round(float(v_prof.min() * 3.6), 1),
        mean_speed_kmh=round(float(v_prof.mean() * 3.6), 1),
        cl_corner=round(cl_c, 3),
        cd_corner=round(cd_c, 3),
        cd_straight=round(cd_s, 3),
        l_over_d=round(lod, 3),
        front_balance_pct=f_bal,
        s_m=track["s_m"],
        speed_ms=v_prof,
        throttle=throttle,
        dt_sec=dt,
        corners=corners_out,
    )
