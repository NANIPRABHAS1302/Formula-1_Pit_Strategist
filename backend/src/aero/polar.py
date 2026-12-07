from __future__ import annotations

from dataclasses import dataclass

from src.aero.params import AeroEraParams


@dataclass(frozen=True)
class AeroPolarState:
    cl: float
    cd: float
    l_over_d: float
    front_balance_pct: float
    drag_reduction: float
    mode: str


def evaluate_polar(
    theta_f: float,
    theta_r: float,
    eta_c: float,
    alpha: float,
    era_params: AeroEraParams,
    in_drs_zone: bool = False,
    in_straight: bool = False,
) -> AeroPolarState:
    """
    Lumped aerodynamic balance surrogate calibrated to circuit speed traps and corner minima.

    Equations:
      C_L = C_L0 + a_f * theta_f + a_r * theta_r - delta_CL(alpha, zone, era)
      C_D = C_D0 + k * C_L_base^2 + c_c * eta_c^2 - delta_DRS(alpha, zone, era)
    """
    tf = float(min(1.0, max(0.0, theta_f)))
    tr = float(min(1.0, max(0.0, theta_r)))
    ec = float(min(1.0, max(0.0, eta_c)))
    al = float(min(1.0, max(0.0, alpha)))

    cl_base = era_params.cl0 + era_params.a_front * tf + era_params.a_rear * tr

    # Era-dependent straight-line drag reduction:
    # 2018-2025: DRS only inside designated DRS zones
    # 2026: Active Aero straight-line mode (X-mode) deployable on any straight (>50% aggression on straights)
    if era_params.has_active_aero:
        active_now = in_straight or in_drs_zone
        zone_gain = 1.0 if in_drs_zone else (0.85 if in_straight else 0.0)
        mode = "ACTIVE_STRAIGHT" if active_now and al > 0.1 else "ACTIVE_CORNER"
    else:
        active_now = in_drs_zone
        zone_gain = 1.0 if in_drs_zone else 0.0
        mode = "DRS_OPEN" if active_now and al > 0.1 else "DRS_CLOSED"

    delta_drs = era_params.drs_drag_delta_max * al * zone_gain if active_now else 0.0
    delta_cl = era_params.drs_cl_delta_max * al * zone_gain if active_now else 0.0

    cl = max(0.6, cl_base - delta_cl)
    cd = max(
        0.35,
        era_params.cd0 + era_params.k_induced * (cl_base**2) + era_params.c_cooling * (ec**2) - delta_drs,
    )

    # Aero balance (% front downforce) around nominal 44% +/- 6%
    front_share = 0.44 + 0.08 * (tf - 0.5) - 0.06 * (tr - 0.5)
    front_balance_pct = round(min(54.0, max(36.0, front_share * 100.0)), 2)

    return AeroPolarState(
        cl=float(cl),
        cd=float(cd),
        l_over_d=float(cl / max(cd, 1e-6)),
        front_balance_pct=front_balance_pct,
        drag_reduction=float(delta_drs),
        mode=mode,
    )
