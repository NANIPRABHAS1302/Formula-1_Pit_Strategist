from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


class RateLimiter:
    """Sliding-window rate limiter enforcing per-second and per-minute caps."""

    def __init__(self, max_per_sec: float = 2.5, max_per_min: int = 28) -> None:
        self.min_interval = 1.0 / max_per_sec
        self.max_per_min = max_per_min
        self._last_call: float = 0.0
        self._minute_window: deque[float] = deque()

    def acquire(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
            now = time.monotonic()

        while self._minute_window and (now - self._minute_window[0]) >= 60.0:
            self._minute_window.popleft()

        if len(self._minute_window) >= self.max_per_min:
            sleep_for = 60.0 - (now - self._minute_window[0]) + 0.05
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.monotonic()
            while self._minute_window and (now - self._minute_window[0]) >= 60.0:
                self._minute_window.popleft()

        self._last_call = now
        self._minute_window.append(now)


class OpenF1Client:
    """Zero-auth historical client for OpenF1 v1 API (2023+ seasons)."""

    def __init__(
        self,
        base_url: str = "https://api.openf1.org/v1",
        user_agent: str = "Formula1PitStrategist/1.0",
        timeout: float = 15.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.limiter = RateLimiter(max_per_sec=2.5, max_per_min=28)
        self.client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": user_agent, "Accept": "application/json"},
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> OpenF1Client:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        for attempt in range(1, self.max_retries + 1):
            self.limiter.acquire()
            try:
                resp = self.client.get(url, params=params)
                if resp.status_code == 200:
                    data = resp.json()
                    return data if isinstance(data, list) else []
                if resp.status_code in (429, 500, 502, 503, 504):
                    backoff = 1.5 * attempt
                    logger.warning("OpenF1 %s returned %s; retrying in %.1fs", endpoint, resp.status_code, backoff)
                    time.sleep(backoff)
                    continue
                logger.warning("OpenF1 %s returned HTTP %s", endpoint, resp.status_code)
                return []
            except httpx.HTTPError as exc:
                logger.warning("OpenF1 request error on %s (attempt %d): %s", endpoint, attempt, exc)
                time.sleep(1.0 * attempt)
        return []

    def get_sessions(self, year: int, session_name: str = "Race") -> pd.DataFrame:
        rows = self._get("sessions", {"year": year, "session_name": session_name})
        return pd.DataFrame(rows)

    def get_laps(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("laps", {"session_key": session_key}))

    def get_stints(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("stints", {"session_key": session_key}))

    def get_pit(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("pit", {"session_key": session_key}))

    def get_weather(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("weather", {"session_key": session_key}))

    def get_race_control(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("race_control", {"session_key": session_key}))

    def get_intervals(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("intervals", {"session_key": session_key}))

    def get_drivers(self, session_key: int) -> pd.DataFrame:
        return pd.DataFrame(self._get("drivers", {"session_key": session_key}))

    def fetch_race_session_bundle(self, session_key: int, season: int, round_number: int, circuit_key: str) -> pd.DataFrame:
        """Fetch and merge laps, stints, pit, weather, race_control, intervals, and drivers."""
        laps = self.get_laps(session_key)
        if laps.empty or "lap_duration" not in laps.columns:
            return pd.DataFrame()

        stints = self.get_stints(session_key)
        pit = self.get_pit(session_key)
        weather = self.get_weather(session_key)
        race_control = self.get_race_control(session_key)
        intervals = self.get_intervals(session_key)
        drivers = self.get_drivers(session_key)

        df = laps.copy()
        df["season"] = season
        df["round_number"] = round_number
        df["circuit"] = circuit_key
        df["session_key"] = session_key
        df["lap_time_sec"] = pd.to_numeric(df["lap_duration"], errors="coerce")
        df = df.dropna(subset=["lap_time_sec", "lap_number", "driver_number"])
        df["lap_number"] = df["lap_number"].astype(int)
        df["driver_number"] = df["driver_number"].astype(int)

        if not drivers.empty and "driver_number" in drivers.columns:
            dmap = drivers.drop_duplicates("driver_number")[
                [c for c in ["driver_number", "name_acronym", "full_name", "team_name"] if c in drivers.columns]
            ]
            df = df.merge(dmap, on="driver_number", how="left")
        df["driver"] = df.get("name_acronym", df["driver_number"].astype(str)).fillna("UNK")
        df["constructor"] = df.get("team_name", "Unknown").fillna("Unknown")

        # Attach tyre compound & tyre age from stints
        df["compound"] = "MEDIUM"
        df["stint_number"] = 1
        df["tyre_age"] = df["lap_number"]
        if not stints.empty and {"driver_number", "lap_start", "lap_end", "compound"}.issubset(stints.columns):
            for _, st in stints.iterrows():
                mask = (
                    (df["driver_number"] == int(st["driver_number"]))
                    & (df["lap_number"] >= int(st["lap_start"]))
                    & (df["lap_number"] <= int(st["lap_end"]))
                )
                comp = str(st["compound"]).upper() if pd.notna(st["compound"]) else "MEDIUM"
                age_start = int(st.get("tyre_age_at_start", 0) or 0)
                df.loc[mask, "compound"] = comp
                df.loc[mask, "stint_number"] = int(st.get("stint_number", 1) or 1)
                df.loc[mask, "tyre_age"] = (df.loc[mask, "lap_number"] - int(st["lap_start"])) + age_start + 1

        # Pit in/out flags
        df["is_pit_in_lap"] = False
        df["is_pit_out_lap"] = df.get("is_pit_out_lap", False).fillna(False).astype(bool)
        if not pit.empty and {"driver_number", "lap_number"}.issubset(pit.columns):
            pit_pairs = set(zip(pit["driver_number"].astype(int), pit["lap_number"].astype(int)))
            df["is_pit_in_lap"] = [
                (int(d), int(l)) in pit_pairs for d, l in zip(df["driver_number"], df["lap_number"])
            ]
            df["is_pit_out_lap"] = df["is_pit_out_lap"] | pd.Series(
                [(int(d), int(l) - 1) in pit_pairs for d, l in zip(df["driver_number"], df["lap_number"])],
                index=df.index,
            )

        # Weather aggregates (median session weather if timestamps missing)
        if not weather.empty:
            df["track_temp"] = float(pd.to_numeric(weather.get("track_temperature", 32.0), errors="coerce").median() or 32.0)
            df["air_temp"] = float(pd.to_numeric(weather.get("air_temperature", 24.0), errors="coerce").median() or 24.0)
            df["humidity"] = float(pd.to_numeric(weather.get("humidity", 50.0), errors="coerce").median() or 50.0)
            df["rainfall"] = float(pd.to_numeric(weather.get("rainfall", 0.0), errors="coerce").max() or 0.0)
        else:
            df["track_temp"] = 32.0
            df["air_temp"] = 24.0
            df["humidity"] = 50.0
            df["rainfall"] = 0.0

        # Safety Car / VSC flags from race_control
        sc_laps: set[int] = set()
        vsc_laps: set[int] = set()
        if not race_control.empty and "message" in race_control.columns:
            for _, rc in race_control.iterrows():
                msg = str(rc.get("message", "")).upper()
                lap_n = rc.get("lap_number")
                if pd.notna(lap_n):
                    ln = int(lap_n)
                    if "VIRTUAL SAFETY CAR" in msg or "VSC" in msg:
                        vsc_laps.update([ln, ln + 1])
                    elif "SAFETY CAR" in msg:
                        sc_laps.update([ln, ln + 1, ln + 2])
        df["safety_car"] = df["lap_number"].isin(sc_laps).astype(int)
        df["vsc"] = df["lap_number"].isin(vsc_laps).astype(int)

        # Gap ahead from intervals
        df["gap_ahead"] = 2.5
        if not intervals.empty and {"driver_number", "interval"}.issubset(intervals.columns):
            iv = intervals.copy()
            iv["interval"] = pd.to_numeric(iv["interval"], errors="coerce")
            med_gap = iv.groupby("driver_number")["interval"].median().to_dict()
            df["gap_ahead"] = df["driver_number"].map(med_gap).fillna(2.5).clip(0.1, 30.0)

        total_laps = int(df["lap_number"].max())
        df["total_laps"] = total_laps
        df["position"] = df.groupby("lap_number")["lap_time_sec"].rank(method="first").astype(int)
        df["race_weekend_id"] = f"{season}_R{round_number:02d}_{circuit_key}"

        keep_cols = [
            "race_weekend_id",
            "season",
            "round_number",
            "circuit",
            "driver",
            "constructor",
            "lap_number",
            "total_laps",
            "position",
            "lap_time_sec",
            "compound",
            "stint_number",
            "tyre_age",
            "is_pit_in_lap",
            "is_pit_out_lap",
            "safety_car",
            "vsc",
            "gap_ahead",
            "track_temp",
            "air_temp",
            "humidity",
            "rainfall",
        ]
        return df[keep_cols].reset_index(drop=True)
