from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AeroEraParams:
    era: str
    label: str
    has_mgu_h: bool
    has_active_aero: bool
    mass_kg: float
    power_kw: float
    frontal_area_m2: float
    cl0: float
    a_front: float
    a_rear: float
    cd0: float
    k_induced: float
    c_cooling: float
    drs_drag_delta_max: float
    drs_cl_delta_max: float
    mu_lat: float
    mu_long: float
    mu_brake: float
    # Lumped PU thermal ODE parameters
    c_th_kj_per_c: float
    q_gen_full_kw: float
    q_gen_idle_kw: float
    h0_w_per_m2_k_per_ms: float
    gamma_cooling: float
    a_rad_m2: float
    t_limit_c: float


ERA_PARAMS: dict[str, AeroEraParams] = {
    "2018-2025": AeroEraParams(
        era="2018-2025",
        label="2018–2025 Ground Effect / Hybrid (DRS + MGU-H)",
        has_mgu_h=True,
        has_active_aero=False,
        mass_kg=798.0,
        power_kw=745.0,
        frontal_area_m2=1.48,
        cl0=2.65,
        a_front=0.58,
        a_rear=0.76,
        cd0=0.72,
        k_induced=0.036,
        c_cooling=0.14,
        drs_drag_delta_max=0.22,
        drs_cl_delta_max=0.34,
        mu_lat=1.62,
        mu_long=1.45,
        mu_brake=1.82,
        c_th_kj_per_c=95.0,
        q_gen_full_kw=335.0,
        q_gen_idle_kw=125.0,
        h0_w_per_m2_k_per_ms=70.0,
        gamma_cooling=1.15,
        a_rad_m2=0.46,
        t_limit_c=118.0,
    ),
    "2022-2025": AeroEraParams(
        era="2022-2025",
        label="2022–2025 Ground Effect (DRS + MGU-H)",
        has_mgu_h=True,
        has_active_aero=False,
        mass_kg=798.0,
        power_kw=745.0,
        frontal_area_m2=1.48,
        cl0=2.65,
        a_front=0.58,
        a_rear=0.76,
        cd0=0.72,
        k_induced=0.036,
        c_cooling=0.14,
        drs_drag_delta_max=0.22,
        drs_cl_delta_max=0.34,
        mu_lat=1.62,
        mu_long=1.45,
        mu_brake=1.82,
        c_th_kj_per_c=95.0,
        q_gen_full_kw=335.0,
        q_gen_idle_kw=125.0,
        h0_w_per_m2_k_per_ms=70.0,
        gamma_cooling=1.15,
        a_rad_m2=0.46,
        t_limit_c=118.0,
    ),
    "2026": AeroEraParams(
        era="2026",
        label="2026 Active Aero (Straight/Corner Mode, No MGU-H)",
        has_mgu_h=False,
        has_active_aero=True,
        mass_kg=768.0,
        power_kw=735.0,
        frontal_area_m2=1.40,
        cl0=2.25,
        a_front=0.54,
        a_rear=0.70,
        cd0=0.64,
        k_induced=0.041,
        c_cooling=0.15,
        drs_drag_delta_max=0.34,
        drs_cl_delta_max=0.70,
        mu_lat=1.58,
        mu_long=1.48,
        mu_brake=1.80,
        c_th_kj_per_c=88.0,
        q_gen_full_kw=320.0,
        q_gen_idle_kw=118.0,
        h0_w_per_m2_k_per_ms=68.0,
        gamma_cooling=1.22,
        a_rad_m2=0.44,
        t_limit_c=116.0,
    ),
}


@dataclass(frozen=True)
class CornerSegment:
    name: str
    s_start_frac: float
    s_end_frac: float
    radius_m: float


@dataclass(frozen=True)
class CircuitTrackProfile:
    key: str
    name: str
    length_m: float
    ambient_temp_c: float
    ref_speed_trap_kmh: float
    ref_min_corner_kmh: float
    corners: tuple[CornerSegment, ...]
    drs_zones: tuple[tuple[float, float], ...]


CIRCUIT_PROFILES: dict[str, CircuitTrackProfile] = {
    "bahrain": CircuitTrackProfile(
        key="bahrain",
        name="Bahrain International Circuit",
        length_m=5412.0,
        ambient_temp_c=27.0,
        ref_speed_trap_kmh=324.0,
        ref_min_corner_kmh=66.0,
        corners=(
            CornerSegment("T1 Hairpin", 0.14, 0.19, 26.0),
            CornerSegment("T4 Right", 0.29, 0.34, 48.0),
            CornerSegment("T5-7 Esses", 0.38, 0.46, 82.0),
            CornerSegment("T8 Hairpin", 0.50, 0.54, 28.0),
            CornerSegment("T10 Blind Left", 0.60, 0.65, 22.0),
            CornerSegment("T11-12 Sweep", 0.72, 0.79, 95.0),
            CornerSegment("T13 Right", 0.82, 0.86, 54.0),
            CornerSegment("T14-15 Final", 0.93, 0.97, 36.0),
        ),
        drs_zones=((0.00, 0.12), (0.20, 0.28), (0.66, 0.71)),
    ),
    "monza": CircuitTrackProfile(
        key="monza",
        name="Autodromo Nazionale Monza",
        length_m=5793.0,
        ambient_temp_c=26.0,
        ref_speed_trap_kmh=349.0,
        ref_min_corner_kmh=72.0,
        corners=(
            CornerSegment("T1-2 Rettifilo", 0.18, 0.22, 24.0),
            CornerSegment("T3 Curva Grande", 0.26, 0.34, 185.0),
            CornerSegment("T4-5 Roggia", 0.41, 0.45, 34.0),
            CornerSegment("T6-7 Lesmos", 0.50, 0.59, 76.0),
            CornerSegment("T8-10 Ascari", 0.71, 0.78, 86.0),
            CornerSegment("T11 Parabolica", 0.90, 0.96, 98.0),
        ),
        drs_zones=((0.00, 0.16), (0.60, 0.70), (0.79, 0.89)),
    ),
    "monaco": CircuitTrackProfile(
        key="monaco",
        name="Circuit de Monaco",
        length_m=3337.0,
        ambient_temp_c=24.0,
        ref_speed_trap_kmh=289.0,
        ref_min_corner_kmh=48.0,
        corners=(
            CornerSegment("T1 Sainte Devote", 0.08, 0.12, 25.0),
            CornerSegment("T3-4 Casino", 0.24, 0.31, 44.0),
            CornerSegment("T5 Mirabeau", 0.35, 0.40, 22.0),
            CornerSegment("T6 Fairmont Hairpin", 0.43, 0.48, 13.0),
            CornerSegment("T7-8 Portier", 0.51, 0.56, 26.0),
            CornerSegment("T10 Nouvelle Chicane", 0.67, 0.71, 20.0),
            CornerSegment("T12 Tabac", 0.75, 0.79, 55.0),
            CornerSegment("T13-16 Swimming Pool", 0.81, 0.88, 36.0),
            CornerSegment("T18 Rascasse", 0.91, 0.96, 17.0),
        ),
        drs_zones=((0.00, 0.07), (0.57, 0.65)),
    ),
    "silverstone": CircuitTrackProfile(
        key="silverstone",
        name="Silverstone Grand Prix Circuit",
        length_m=5891.0,
        ambient_temp_c=20.0,
        ref_speed_trap_kmh=326.0,
        ref_min_corner_kmh=78.0,
        corners=(
            CornerSegment("T1-2 Abbey/Farm", 0.07, 0.13, 145.0),
            CornerSegment("T3-4 Village/Loop", 0.16, 0.22, 34.0),
            CornerSegment("T6 Brooklands", 0.33, 0.38, 42.0),
            CornerSegment("T7 Luffield", 0.40, 0.45, 48.0),
            CornerSegment("T9 Copse", 0.54, 0.58, 155.0),
            CornerSegment("T10-14 Maggotts/Becketts", 0.62, 0.72, 118.0),
            CornerSegment("T15 Stowe", 0.83, 0.88, 86.0),
            CornerSegment("T16-18 Vale/Club", 0.92, 0.97, 36.0),
        ),
        drs_zones=((0.23, 0.32), (0.73, 0.82)),
    ),
    "singapore": CircuitTrackProfile(
        key="singapore",
        name="Marina Bay Street Circuit",
        length_m=4940.0,
        ambient_temp_c=31.0,
        ref_speed_trap_kmh=314.0,
        ref_min_corner_kmh=62.0,
        corners=(
            CornerSegment("T1-3 Sheares", 0.08, 0.14, 34.0),
            CornerSegment("T5 Right", 0.22, 0.26, 38.0),
            CornerSegment("T7 Memorial", 0.39, 0.44, 28.0),
            CornerSegment("T8-9 Complex", 0.47, 0.53, 30.0),
            CornerSegment("T10-12 Anderson", 0.58, 0.64, 32.0),
            CornerSegment("T13 Hairpin", 0.68, 0.72, 22.0),
            CornerSegment("T14 Right", 0.83, 0.87, 30.0),
            CornerSegment("T16-19 Final Chicane", 0.90, 0.96, 36.0),
        ),
        drs_zones=((0.00, 0.07), (0.27, 0.38), (0.73, 0.82)),
    ),
    "spa": CircuitTrackProfile(
        key="spa",
        name="Circuit de Spa-Francorchamps",
        length_m=7004.0,
        ambient_temp_c=19.0,
        ref_speed_trap_kmh=338.0,
        ref_min_corner_kmh=64.0,
        corners=(
            CornerSegment("T1 La Source", 0.05, 0.09, 20.0),
            CornerSegment("T2-4 Eau Rouge/Raidillon", 0.14, 0.20, 170.0),
            CornerSegment("T5-7 Les Combes", 0.33, 0.39, 54.0),
            CornerSegment("T8-9 Bruxelles", 0.43, 0.49, 44.0),
            CornerSegment("T10 Pouhon", 0.54, 0.60, 132.0),
            CornerSegment("T12-14 Fagnes/Stavelot", 0.66, 0.74, 68.0),
            CornerSegment("T17 Blanchimont", 0.84, 0.88, 210.0),
            CornerSegment("T18-19 Bus Stop", 0.93, 0.97, 22.0),
        ),
        drs_zones=((0.21, 0.32), (0.76, 0.83), (0.98, 1.00)),
    ),
}


def get_era_params(era: str) -> AeroEraParams:
    key = era.strip()
    if key in ERA_PARAMS:
        return ERA_PARAMS[key]
    if "2026" in key:
        return ERA_PARAMS["2026"]
    return ERA_PARAMS["2022-2025"]


def get_track_profile(circuit: str) -> CircuitTrackProfile:
    key = circuit.lower().strip()
    alias = {
        "marina_bay": "singapore",
        "albert_park": "bahrain",
        "melbourne": "bahrain",
        "catalunya": "silverstone",
        "barcelona": "silverstone",
        "suzuka": "silverstone",
        "jeddah": "monza",
        "baku": "monza",
        "las_vegas": "monza",
        "vegas": "monza",
        "americas": "bahrain",
        "austin": "bahrain",
        "interlagos": "bahrain",
        "miami": "bahrain",
        "abu_dhabi": "bahrain",
        "yas_marina": "bahrain",
    }
    return CIRCUIT_PROFILES.get(key) or CIRCUIT_PROFILES.get(alias.get(key, "bahrain"), CIRCUIT_PROFILES["bahrain"])


def discretize_track(profile: CircuitTrackProfile, n_nodes: int = 220) -> dict[str, np.ndarray]:
    """Discretize circuit into distance, curvature kappa (1/m), and straight/DRS-zone flags."""
    s = np.linspace(0.0, profile.length_m, n_nodes)
    s_frac = s / profile.length_m
    kappa = np.zeros(n_nodes, dtype=np.float64)
    in_drs = np.zeros(n_nodes, dtype=bool)
    in_straight = np.ones(n_nodes, dtype=bool)

    for corner in profile.corners:
        mask = (s_frac >= corner.s_start_frac) & (s_frac <= corner.s_end_frac)
        if not np.any(mask):
            continue
        # Smooth bell-shaped curvature profile across corner entry -> apex -> exit
        u = (s_frac[mask] - corner.s_start_frac) / max(1e-6, corner.s_end_frac - corner.s_start_frac)
        shape = np.sin(np.pi * u) ** 1.3
        kappa[mask] = np.maximum(kappa[mask], shape / max(8.0, corner.radius_m))
        in_straight[mask] = False

    for z0, z1 in profile.drs_zones:
        in_drs |= (s_frac >= z0) & (s_frac <= z1)

    return {
        "s_m": s,
        "s_frac": s_frac,
        "ds_m": np.full(n_nodes, profile.length_m / max(1, n_nodes - 1), dtype=np.float64),
        "kappa": kappa,
        "in_drs": in_drs,
        "in_straight": in_straight,
    }
