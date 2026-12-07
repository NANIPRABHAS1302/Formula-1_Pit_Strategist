from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.aero.params import discretize_track, get_era_params, get_track_profile
from src.aero.qss_lapsim import QssLapResult, _solve_qss_speed_profile
from src.aero.thermal import integrate_pu_thermal_ode
from src.data.sample_generator import COMPOUND_PHYSICS
from src.optimization.constraints import EvaluationResult, compute_constraint_violations
from src.simulation.physics import compute_pit_loss, get_circuit_spec

COMPOUND_ORDER: tuple[str, str, str] = ("SOFT", "MEDIUM", "HARD")


@dataclass(frozen=True)
class CrnScenario:
    sc_lap: int | None
    track_temp_delta: float


class F1Problem:
    """
    Joint Aero-Thermal & Pit-Strategy constrained stochastic optimization problem.

    Decision vector x in [0, 1]^9:
      x[0]: theta_f  (front wing)
      x[1]: theta_r  (rear wing)
      x[2]: eta_c    (cooling opening)
      x[3]: alpha    (DRS / Active Aero deployment aggression)
      x[4]: p1       (first pit stop fraction)
      x[5]: p2       (second pit stop fraction; > 0.90 => 1-stop)
      x[6]: k0       (stint 1 compound)
      x[7]: k1       (stint 2 compound)
      x[8]: k2       (stint 3 compound)

    Objective:
      F(x) = E_w[T_race(x, w)] + lambda_cvar * CVaR_0.9[T_race(x, w)]
    evaluated over identical Common Random Numbers (CRN) Safety Car scenarios.
    """

    dim: int = 9

    def __init__(
        self,
        circuit: str = "bahrain",
        era: str = "2026",
        lambda_cvar: float = 0.15,
        n_scenarios: int = 12,
        crn_seed: int = 2026,
        min_thermal_margin_c: float = 0.0,
        qss_nodes: int = 80,
    ) -> None:
        self.circuit = circuit.lower()
        self.era = era
        self.lambda_cvar = float(lambda_cvar)
        self.min_thermal_margin_c = float(min_thermal_margin_c)

        self.circuit_spec = get_circuit_spec(self.circuit)
        self.track_profile = get_track_profile(self.circuit)
        self.era_params = get_era_params(self.era)
        self.track_grid = discretize_track(self.track_profile, n_nodes=qss_nodes)

        # Reference QSS lap time at nominal setup
        _, _, dt_ref, *_ = _solve_qss_speed_profile(
            0.5, 0.5, 0.5, 0.7, self.era_params, self.track_grid
        )
        self.ref_qss_lap_sec = float(dt_ref.sum())

        # Pre-generate shared CRN Safety Car scenarios
        rng = np.random.default_rng(crn_seed)
        self.scenarios: list[CrnScenario] = []
        total = self.circuit_spec.total_laps
        for _ in range(n_scenarios):
            has_sc = rng.random() < self.circuit_spec.sc_base_rate
            sc_l = int(rng.integers(max(6, int(total * 0.14)), max(10, int(total * 0.82)))) if has_sc else None
            t_delta = float(rng.normal(0.0, 2.5))
            self.scenarios.append(CrnScenario(sc_lap=sc_l, track_temp_delta=t_delta))

        # Precompute compound degradation tables by tyre age for microsecond-fast race rollout
        self._deg_table: dict[str, np.ndarray] = {}
        max_age = total + 2
        ages = np.arange(1, max_age + 1, dtype=np.float64)
        for comp in COMPOUND_ORDER:
            cp = COMPOUND_PHYSICS[comp]
            cliff_ex = np.maximum(0.0, ages - cp["cliff_lap"])
            deg = (
                cp["pace_delta"]
                + (cp["deg_linear"] * ages + cp["deg_quad"] * (ages**2) + 0.19 * (cliff_ex**1.42))
                * self.circuit_spec.tyre_stress
            )
            self._deg_table[comp] = deg

        # Fuel burn vector across laps 1..total
        fuel_rate = 0.028 if self.era == "2026" else 0.032
        self._fuel_vec = np.array([(total - l) * fuel_rate for l in range(1, total + 1)], dtype=np.float64)
        self._base_race_time = total * self.circuit_spec.base_lap_sec + 4.2 + float(self._fuel_vec.sum())

        # Cache aero evaluations rounded to 3 decimals for repeated DP/grid calls
        self._aero_cache: dict[tuple[int, int, int, int], tuple[float, float, float]] = {}

    @staticmethod
    def decode_compound(u: float) -> str:
        if u < 1.0 / 3.0:
            return "SOFT"
        if u < 2.0 / 3.0:
            return "MEDIUM"
        return "HARD"

    def decode(self, x: np.ndarray) -> dict[str, Any]:
        xc = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        total = self.circuit_spec.total_laps
        theta_f, theta_r, eta_c, alpha = float(xc[0]), float(xc[1]), float(xc[2]), float(xc[3])
        c0 = self.decode_compound(float(xc[6]))
        c1 = self.decode_compound(float(xc[7]))
        c2 = self.decode_compound(float(xc[8]))

        is_one_stop = float(xc[5]) > 0.88
        if is_one_stop:
            p1 = int(round(6 + float(xc[4]) * (total - 12)))
            pit_laps = [p1]
            compounds = [c0, c1]
            stint_lengths = [p1, total - p1]
        else:
            raw_a = int(round(6 + float(xc[4]) * (total - 16)))
            raw_b = int(round(12 + (float(xc[5]) / 0.88) * (total - 18)))
            p1, p2 = (raw_a, raw_b) if raw_a <= raw_b else (raw_b, raw_a)
            if p2 - p1 < 5:
                p2 = min(total - 6, p1 + 5)
            pit_laps = [p1, p2]
            compounds = [c0, c1, c2]
            stint_lengths = [p1, p2 - p1, total - p2]

        return {
            "theta_f": round(theta_f, 4),
            "theta_r": round(theta_r, 4),
            "eta_c": round(eta_c, 4),
            "alpha": round(alpha, 4),
            "stops": len(pit_laps),
            "pit_laps": pit_laps,
            "compounds": compounds,
            "stint_lengths": stint_lengths,
        }

    def evaluate_aero_thermal(self, theta_f: float, theta_r: float, eta_c: float, alpha: float) -> tuple[float, float, float]:
        key = (int(round(theta_f * 200)), int(round(theta_r * 200)), int(round(eta_c * 200)), int(round(alpha * 200)))
        if key in self._aero_cache:
            return self._aero_cache[key]

        v_prof, throttle, dt, cl_c, cd_c, cd_s, lod, f_bal = _solve_qss_speed_profile(
            theta_f, theta_r, eta_c, alpha, self.era_params, self.track_grid
        )
        delta_t_aero = float(dt.sum()) - self.ref_qss_lap_sec
        qss_stub = QssLapResult(
            circuit=self.track_profile.key,
            circuit_name=self.track_profile.name,
            era=self.era_params.era,
            lap_time_sec=float(dt.sum()),
            ref_lap_time_sec=self.ref_qss_lap_sec,
            delta_t_aero_sec=delta_t_aero,
            speed_trap_kmh=float(v_prof.max() * 3.6),
            min_corner_kmh=float(v_prof.min() * 3.6),
            mean_speed_kmh=float(v_prof.mean() * 3.6),
            cl_corner=cl_c,
            cd_corner=cd_c,
            cd_straight=cd_s,
            l_over_d=lod,
            front_balance_pct=f_bal,
            s_m=self.track_grid["s_m"],
            speed_ms=v_prof,
            throttle=throttle,
            dt_sec=dt,
            corners=[],
        )
        therm = integrate_pu_thermal_ode(qss_stub, eta_c=eta_c, era_params=self.era_params)
        out = (delta_t_aero, therm.peak_temp_c, therm.thermal_margin_c)
        self._aero_cache[key] = out
        return out

    def evaluate_race_scenarios(
        self,
        delta_t_aero_sec: float,
        pit_laps: list[int],
        compounds: list[str],
        stint_lengths: list[int],
    ) -> tuple[float, float, float]:
        """Compute expected race time, CVaR_0.9, and composite risk-averse objective over CRN scenarios."""
        total = self.circuit_spec.total_laps
        # Base tyre degradation cost summed across stints
        base_deg_sum = 0.0
        for comp, slen in zip(compounds, stint_lengths):
            if slen > 0:
                base_deg_sum += float(self._deg_table[comp][:slen].sum())

        green_pit_loss = compute_pit_loss(self.circuit_spec, safety_car=False)
        sc_pit_loss = compute_pit_loss(self.circuit_spec, safety_car=True)

        times = np.empty(len(self.scenarios), dtype=np.float64)
        for idx, scen in enumerate(self.scenarios):
            temp_mult = 1.0 + 0.008 * scen.track_temp_delta
            sc_laps_set = set(range(scen.sc_lap, min(total, scen.sc_lap + 3))) if scen.sc_lap else set()
            n_sc = len(sc_laps_set)

            # Discount pit loss if a scheduled pit lap falls near/within SC window (opportunistic pit reaction +/-2 laps)
            pit_total = 0.0
            for pl in pit_laps:
                if scen.sc_lap is not None and abs(pl - scen.sc_lap) <= 2:
                    pit_total += sc_pit_loss
                else:
                    pit_total += green_pit_loss

            # SC laps add fixed neutralization time independent of car setup (reduced aero sensitivity on SC laps)
            green_laps = total - n_sc
            sc_extra = n_sc * (self.circuit_spec.base_lap_sec * 0.34)
            aero_race_delta = green_laps * delta_t_aero_sec
            times[idx] = self._base_race_time + aero_race_delta + base_deg_sum * temp_mult + pit_total + sc_extra

        expected_t = float(times.mean())
        # CVaR_0.9 = mean of top 10% worst-case race times
        sorted_t = np.sort(times)
        tail_k = max(1, int(np.ceil(0.10 * len(sorted_t))))
        cvar_90 = float(sorted_t[-tail_k:].mean())
        obj = expected_t + self.lambda_cvar * (cvar_90 - expected_t)
        return expected_t, cvar_90, obj

    def evaluate(self, x: np.ndarray) -> EvaluationResult:
        x_raw = np.asarray(x, dtype=np.float64)
        dec = self.decode(x_raw)
        delta_t_aero, peak_temp_c, thermal_margin_c = self.evaluate_aero_thermal(
            dec["theta_f"], dec["theta_r"], dec["eta_c"], dec["alpha"]
        )
        exp_t, cvar_90, obj = self.evaluate_race_scenarios(
            delta_t_aero, dec["pit_laps"], dec["compounds"], dec["stint_lengths"]
        )
        total_viol, viol_dict = compute_constraint_violations(
            x=x_raw,
            peak_temp_c=peak_temp_c,
            t_limit_c=self.era_params.t_limit_c,
            compounds_used=dec["compounds"],
            stint_lengths=dec["stint_lengths"],
            min_thermal_margin_c=self.min_thermal_margin_c,
        )
        return EvaluationResult(
            x=np.clip(x_raw, 0.0, 1.0),
            objective=round(obj, 4),
            expected_race_time=round(exp_t, 4),
            cvar_90=round(cvar_90, 4),
            total_violation=round(total_viol, 5),
            feasible=total_viol <= 1e-9,
            thermal_margin_c=round(thermal_margin_c, 3),
            peak_temp_c=round(peak_temp_c, 2),
            delta_t_aero_sec=round(delta_t_aero, 4),
            violations=viol_dict,
            decoded=dec,
        )
