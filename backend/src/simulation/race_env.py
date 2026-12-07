from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.data.sample_generator import CIRCUITS, COMPOUND_PHYSICS, CircuitSpec
from src.simulation.physics import (
    DRY_COMPOUNDS,
    compute_lap_time_physics,
    compute_pit_loss,
    get_circuit_spec,
    has_satisfied_two_compound_rule,
)

ACTION_STAY_OUT = 0
ACTION_PIT_SOFT = 1
ACTION_PIT_MEDIUM = 2
ACTION_PIT_HARD = 3
ACTION_PIT_INTER = 4

ACTION_TO_COMPOUND: dict[int, str] = {
    ACTION_PIT_SOFT: "SOFT",
    ACTION_PIT_MEDIUM: "MEDIUM",
    ACTION_PIT_HARD: "HARD",
    ACTION_PIT_INTER: "INTERMEDIATE",
}

COMPOUND_INDEX: dict[str, int] = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
}


class F1RaceEnv(gym.Env):
    """Gymnasium F1 Pit Strategy Environment with FIA-compliant action_masks() for MaskablePPO."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        circuit: str = "bahrain",
        start_compound: str = "MEDIUM",
        grid_position: int = 5,
        track_temp: float | None = None,
        rainfall_mode: str = "dry",
        rain_window: tuple[int, int] | None = None,
        sc_lap: int | None = None,
        vsc_lap: int | None = None,
        gap_ahead_init: float = 1.6,
        constructor_pace_offset: float = -0.15,
        reg_era: str = "2022-2025",
        randomize_domain: bool = False,
        stochastic_noise: bool = True,
    ) -> None:
        super().__init__()
        self.default_circuit = circuit.lower()
        self.default_start_compound = start_compound.upper()
        self.default_grid_position = int(grid_position)
        self.default_track_temp = track_temp
        self.default_rainfall_mode = rainfall_mode
        self.default_rain_window = rain_window
        self.default_sc_lap = sc_lap
        self.default_vsc_lap = vsc_lap
        self.default_gap_ahead_init = float(gap_ahead_init)
        self.default_constructor_pace_offset = float(constructor_pace_offset)
        self.default_reg_era = reg_era
        self.randomize_domain = randomize_domain
        self.stochastic_noise = stochastic_noise

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(17,), dtype=np.float32)

        self._rng = np.random.default_rng(42)
        self.spec: CircuitSpec = get_circuit_spec(self.default_circuit)
        self._init_episode_state()

    def _init_episode_state(self) -> None:
        self.current_lap = 1
        self.compound = self.default_start_compound
        self.tyre_age = 1
        self.stops_made = 0
        self.compounds_used: set[str] = {self.compound}
        self.wet_race = False
        self.total_time_sec = 0.0
        self.gap_ahead = self.default_gap_ahead_init
        self.track_temp = self.default_track_temp if self.default_track_temp is not None else self.spec.default_track_temp
        self.sc_laps: set[int] = set()
        self.vsc_laps: set[int] = set()
        self.rain_laps: set[int] = set()
        self.stints: list[dict[str, Any]] = [{"compound": self.compound, "start_lap": 1, "end_lap": 1}]
        self.lap_history: list[dict[str, Any]] = []
        self.pit_laps: list[int] = []
        self.reg_era = self.default_reg_era
        self.constructor_pace_offset = self.default_constructor_pace_offset
        self.grid_position = self.default_grid_position

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        if self.randomize_domain and "circuit" not in opts:
            ckey = str(self._rng.choice(list(CIRCUITS.keys())))
            self.spec = get_circuit_spec(ckey)
            self.track_temp = float(np.clip(self.spec.default_track_temp + self._rng.normal(0.0, 4.0), 15.0, 50.0))
            self.compound = str(self._rng.choice(["SOFT", "MEDIUM", "HARD"], p=[0.25, 0.60, 0.15]))
            self.gap_ahead = float(self._rng.uniform(0.5, 4.5))
            self.reg_era = str(self._rng.choice(["2022-2025", "2026"], p=[0.75, 0.25]))
            self.constructor_pace_offset = float(self._rng.uniform(-0.4, 0.5))
            self.grid_position = int(self._rng.integers(1, 17))
        else:
            ckey = str(opts.get("circuit", self.default_circuit))
            self.spec = get_circuit_spec(ckey)
            self.track_temp = float(
                opts.get("track_temp", self.default_track_temp if self.default_track_temp is not None else self.spec.default_track_temp)
            )
            self.compound = str(opts.get("start_compound", self.default_start_compound)).upper()
            self.gap_ahead = float(opts.get("gap_ahead_init", self.default_gap_ahead_init))
            self.reg_era = str(opts.get("reg_era", self.default_reg_era))
            self.constructor_pace_offset = float(opts.get("constructor_pace_offset", self.default_constructor_pace_offset))
            self.grid_position = int(opts.get("grid_position", self.default_grid_position))

        self.current_lap = 1
        self.tyre_age = 1
        self.stops_made = 0
        self.compounds_used = {self.compound}
        self.total_time_sec = (self.grid_position - 1) * 0.42
        self.stints = [{"compound": self.compound, "start_lap": 1, "end_lap": 1}]
        self.lap_history = []
        self.pit_laps = []

        # Safety Car & VSC schedule
        self.sc_laps = set()
        self.vsc_laps = set()
        sc_lap = opts.get("sc_lap", self.default_sc_lap)
        vsc_lap = opts.get("vsc_lap", self.default_vsc_lap)
        if sc_lap is not None and 2 <= int(sc_lap) < self.spec.total_laps:
            s0 = int(sc_lap)
            self.sc_laps.update(range(s0, min(self.spec.total_laps, s0 + 3)))
        elif self.randomize_domain and self._rng.random() < self.spec.sc_base_rate:
            s0 = int(self._rng.integers(6, max(8, self.spec.total_laps - 7)))
            self.sc_laps.update(range(s0, min(self.spec.total_laps, s0 + 3)))

        if vsc_lap is not None and 2 <= int(vsc_lap) < self.spec.total_laps:
            v0 = int(vsc_lap)
            self.vsc_laps.update([v0, min(self.spec.total_laps, v0 + 1)])

        # Rainfall schedule
        self.rain_laps = set()
        rain_mode = str(opts.get("rainfall_mode", self.default_rainfall_mode)).lower()
        rain_window = opts.get("rain_window", self.default_rain_window)
        if rain_window is not None:
            r0, r1 = int(rain_window[0]), int(rain_window[1])
            self.rain_laps.update(range(max(1, r0), min(self.spec.total_laps, r1) + 1))
        elif rain_mode == "wet":
            self.rain_laps.update(range(1, self.spec.total_laps + 1))
        elif rain_mode == "mixed":
            r0 = int(self.spec.total_laps * 0.35)
            r1 = int(self.spec.total_laps * 0.65)
            self.rain_laps.update(range(r0, r1 + 1))
        elif self.randomize_domain and self._rng.random() < 0.14:
            r0 = int(self._rng.integers(10, max(12, int(self.spec.total_laps * 0.55))))
            r1 = min(self.spec.total_laps, r0 + int(self._rng.integers(8, 18)))
            self.rain_laps.update(range(r0, r1 + 1))

        self.wet_race = len(self.rain_laps) > 0
        if self.current_lap in self.rain_laps and self.compound in DRY_COMPOUNDS:
            self.compound = "INTERMEDIATE"
            self.compounds_used = {self.compound}
            self.stints = [{"compound": self.compound, "start_lap": 1, "end_lap": 1}]

        return self._get_obs(), {"circuit": self.spec.key, "total_laps": self.spec.total_laps}

    def _current_rainfall(self) -> float:
        return 0.55 if self.current_lap in self.rain_laps else 0.0

    def action_masks(self) -> np.ndarray:
        """Boolean action mask enforcing FIA 2-compound rule and realistic pit windows."""
        mask = np.array([True, True, True, True, True], dtype=bool)
        total = self.spec.total_laps
        rain = self._current_rainfall()
        is_wet_now = rain >= 0.2
        is_sc_now = (self.current_lap in self.sc_laps) or (self.current_lap in self.vsc_laps)

        # Cannot pit on lap 1 or final lap
        if self.current_lap <= 1 or self.current_lap >= total:
            mask[1:] = False
            return mask

        # Weather compound gating
        if is_wet_now:
            mask[ACTION_PIT_SOFT] = False
            mask[ACTION_PIT_MEDIUM] = False
            mask[ACTION_PIT_HARD] = False
            if self.compound == "INTERMEDIATE":
                mask[ACTION_PIT_INTER] = self.tyre_age >= 14
        else:
            mask[ACTION_PIT_INTER] = False

        # Prevent immediate back-to-back stops unless switching for rain crossover or SC opportunism
        weather_mismatch = (is_wet_now and self.compound in DRY_COMPOUNDS) or (
            (not is_wet_now) and self.compound not in DRY_COMPOUNDS
        )
        if self.tyre_age < 5 and not weather_mismatch and not is_sc_now:
            mask[1:] = False

        # Cap maximum pit stops at 4 unless weather crossover forces a switch
        if self.stops_made >= 4 and not weather_mismatch:
            mask[1:] = False

        # Enforce mandatory FIA 2-compound rule on dry races before the final lap
        two_comp_ok = has_satisfied_two_compound_rule(self.compounds_used, wet_race=self.wet_race)
        if two_comp_ok and not weather_mismatch and (total - self.current_lap) <= 7 and not is_sc_now:
            mask[1:] = False
        if not two_comp_ok and not is_wet_now and self.current_lap >= total - 2:
            mask[ACTION_STAY_OUT] = False
            for act, comp in ACTION_TO_COMPOUND.items():
                if comp in DRY_COMPOUNDS and comp not in self.compounds_used:
                    mask[act] = True
                else:
                    mask[act] = False

        if not mask.any():
            mask[ACTION_STAY_OUT] = True
        return mask

    def _get_obs(self) -> np.ndarray:
        total = max(1, self.spec.total_laps)
        comp_oh = np.zeros(4, dtype=np.float32)
        comp_oh[COMPOUND_INDEX.get(self.compound, 1)] = 1.0
        cliff = COMPOUND_PHYSICS.get(self.compound, COMPOUND_PHYSICS["MEDIUM"])["cliff_lap"]
        two_comp_ok = float(has_satisfied_two_compound_rule(self.compounds_used, wet_race=self.wet_race))
        sc_active = float((self.current_lap in self.sc_laps) or (self.current_lap in self.vsc_laps))
        rain = self._current_rainfall()
        is_wet_now = rain >= 0.2
        weather_mismatch = float(
            (is_wet_now and self.compound in DRY_COMPOUNDS) or ((not is_wet_now) and self.compound not in DRY_COMPOUNDS)
        )

        obs = np.array(
            [
                self.current_lap / total,
                (total - self.current_lap) / total,
                comp_oh[0],
                comp_oh[1],
                comp_oh[2],
                comp_oh[3],
                min(2.5, self.tyre_age / max(1.0, cliff)),
                min(4.0, self.stops_made) / 4.0,
                two_comp_ok,
                rain,
                sc_active,
                min(5.0, self.gap_ahead) / 5.0,
                (self.track_temp - 30.0) / 20.0,
                float(self.spec.is_street),
                self.spec.tyre_stress,
                self.spec.pit_loss_sec / 25.0,
                weather_mismatch,
            ],
            dtype=np.float32,
        )
        return obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        mask = self.action_masks()
        if not mask[action]:
            # Fallback to first valid action if invalid action passed directly
            action = int(np.argmax(mask))

        is_sc = self.current_lap in self.sc_laps
        is_vsc = (self.current_lap in self.vsc_laps) and not is_sc
        rain = self._current_rainfall()
        noise = float(self._rng.normal(0.0, 0.16)) if self.stochastic_noise else 0.0

        lap_time = compute_lap_time_physics(
            circuit=self.spec,
            lap_number=self.current_lap,
            compound=self.compound,
            tyre_age=self.tyre_age,
            track_temp=self.track_temp,
            rainfall=rain,
            gap_ahead=self.gap_ahead,
            safety_car=is_sc,
            vsc=is_vsc,
            constructor_pace_offset=self.constructor_pace_offset,
            reg_era=self.reg_era,
            noise_sec=noise,
        )

        pitted = action != ACTION_STAY_OUT
        pit_loss = 0.0
        if pitted:
            pit_loss = compute_pit_loss(self.spec, safety_car=is_sc, vsc=is_vsc)
            lap_time += pit_loss

        self.total_time_sec += lap_time

        self.stints[-1]["end_lap"] = self.current_lap
        self.lap_history.append(
            {
                "lap": self.current_lap,
                "compound": self.compound,
                "tyre_age": self.tyre_age,
                "lap_time_sec": round(lap_time, 3),
                "cumulative_time_sec": round(self.total_time_sec, 3),
                "pitted": pitted,
                "pit_loss_sec": round(pit_loss, 3),
                "safety_car": is_sc,
                "vsc": is_vsc,
                "rainfall": rain,
                "gap_ahead": round(self.gap_ahead, 2),
            }
        )

        # Reward: negative normalized time above par base lap (lower total race time => higher reward)
        par_lap = self.spec.base_lap_sec + (self.spec.base_lap_sec * 0.34 if is_sc else (self.spec.base_lap_sec * 0.22 if is_vsc else 0.0))
        reward = -(lap_time - par_lap) / 10.0

        # Update tyre & traffic state after pit stop
        if pitted:
            next_compound = ACTION_TO_COMPOUND[action]
            self.pit_laps.append(self.current_lap)
            self.stops_made += 1
            self.compound = next_compound
            self.compounds_used.add(next_compound)
            self.tyre_age = 1
            # Pitting into clean air reduces dirty-air penalty temporarily
            self.gap_ahead = min(4.5, self.gap_ahead + 1.8)
            if self.current_lap < self.spec.total_laps:
                self.stints.append(
                    {"compound": self.compound, "start_lap": self.current_lap + 1, "end_lap": self.current_lap + 1}
                )
        else:
            self.tyre_age += 1
            # Traffic dynamics: faster fresh tyres close gap; SC compresses field
            if is_sc:
                self.gap_ahead = 0.7
            else:
                drift = -0.14 if self.tyre_age < 10 else 0.08
                self.gap_ahead = float(np.clip(self.gap_ahead + drift, 0.35, 6.0))

        terminated = self.current_lap >= self.spec.total_laps
        if not terminated:
            self.current_lap += 1
        else:
            # FIA two-compound compliance check at checkered flag
            if not has_satisfied_two_compound_rule(self.compounds_used, wet_race=self.wet_race):
                reward -= 25.0
                self.total_time_sec += 60.0

        info = {
            "total_time_sec": round(self.total_time_sec, 3),
            "stops_made": self.stops_made,
            "pit_laps": list(self.pit_laps),
            "compounds_used": sorted(self.compounds_used),
            "two_compound_valid": has_satisfied_two_compound_rule(self.compounds_used, wet_race=self.wet_race),
            "stints": self.stints,
        }
        return self._get_obs(), float(reward), terminated, False, info
