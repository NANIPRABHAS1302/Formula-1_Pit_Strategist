from __future__ import annotations

import logging
import time
from typing import Any

import httpx
import pandas as pd

logger = logging.getLogger(__name__)


class JolpicaClient:
    """Zero-auth Ergast-compatible F1 client for Jolpica-F1."""

    def __init__(
        self,
        base_url: str = "https://api.jolpi.ca/ergast/f1",
        user_agent: str = "Formula1PitStrategist/1.0 (https://github.com/NANIPRABHAS1302/Formula-1_Pit_Strategist)",
        timeout: float = 15.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": user_agent, "Accept": "application/json"},
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> JolpicaClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.get(url, params=params)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.2 * attempt)
                    continue
                logger.warning("Jolpica %s returned HTTP %s", path, resp.status_code)
                return {}
            except httpx.HTTPError as exc:
                logger.warning("Jolpica error on %s (attempt %d): %s", path, attempt, exc)
                time.sleep(1.0 * attempt)
        return {}

    def get_constructor_standings(self, season: int | str = "current") -> pd.DataFrame:
        payload = self._get_json(f"{season}/constructorStandings.json")
        lists = payload.get("MRData", {}).get("StandingsTable", {}).get("StandingsLists", [])
        if not lists:
            return pd.DataFrame()
        rows = []
        for entry in lists[0].get("ConstructorStandings", []):
            constructor = entry.get("Constructor", {})
            rows.append(
                {
                    "position": int(entry.get("position", 0)),
                    "points": float(entry.get("points", 0.0)),
                    "wins": int(entry.get("wins", 0)),
                    "constructor_id": constructor.get("constructorId", ""),
                    "constructor": constructor.get("name", ""),
                    "nationality": constructor.get("nationality", ""),
                }
            )
        return pd.DataFrame(rows)

    def get_race_results(self, season: int, round_number: int) -> pd.DataFrame:
        payload = self._get_json(f"{season}/{round_number}/results.json")
        races = payload.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return pd.DataFrame()
        race = races[0]
        rows = []
        for res in race.get("Results", []):
            driver = res.get("Driver", {})
            constructor = res.get("Constructor", {})
            rows.append(
                {
                    "season": season,
                    "round_number": round_number,
                    "race_name": race.get("raceName", ""),
                    "circuit_id": race.get("Circuit", {}).get("circuitId", ""),
                    "driver": driver.get("code", driver.get("familyName", "UNK")),
                    "constructor": constructor.get("name", "Unknown"),
                    "grid": int(res.get("grid", 0)),
                    "position": int(res.get("position", 20)),
                    "points": float(res.get("points", 0.0)),
                    "status": res.get("status", "Finished"),
                    "laps_completed": int(res.get("laps", 0)),
                }
            )
        return pd.DataFrame(rows)

    def get_pitstops(self, season: int, round_number: int) -> pd.DataFrame:
        payload = self._get_json(f"{season}/{round_number}/pitstops.json", params={"limit": 200})
        races = payload.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return pd.DataFrame()
        rows = []
        for ps in races[0].get("PitStops", []):
            rows.append(
                {
                    "season": season,
                    "round_number": round_number,
                    "driver_id": ps.get("driverId", ""),
                    "lap_number": int(ps.get("lap", 0)),
                    "stop_number": int(ps.get("stop", 1)),
                    "duration_sec": pd.to_numeric(ps.get("duration"), errors="coerce"),
                }
            )
        return pd.DataFrame(rows)
