"""Offline fake of the OpenF1 HTTP API, built from its documented fields.

``FakeOpenF1.fetch`` replaces ``src.openf1_loader._fetch`` in tests. It parses
the request URL like the real server would (path, equality filters and the
``date>=`` / ``date<=`` operators) and records every request so tests can assert
on caching and retries.

Session 9001 (Qualifying, meeting 1229) layout, identical for each driver:

    lap 1  out lap   (pit out)          105.0 s
    lap 2  push                          90.x s
    lap 3  push                          90.x s
    lap 4  in lap    (lap 5 is pit out)  100.0 s
    lap 5  out lap   (pit out)           104.0 s
    lap 6  push                          89.x s
    lap 7  no time recorded (red flag)   None
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple
from urllib.parse import unquote

import numpy as np
import pandas as pd

QUALI_KEY = 9001
RACE_KEY = 9002
SESSION_START = pd.Timestamp("2024-03-01T15:00:00", tz="UTC")

MEETINGS: List[Dict[str, Any]] = [
    {"meeting_key": 1230, "meeting_name": "Saudi Arabian Grand Prix",
     "date_start": "2024-03-07T12:30:00+00:00", "year": 2024, "is_cancelled": False},
    {"meeting_key": 1, "meeting_name": "Pre-Season Testing",
     "date_start": "2024-02-21T07:00:00+00:00", "year": 2024, "is_cancelled": False},
    {"meeting_key": 1229, "meeting_name": "Bahrain Grand Prix",
     "date_start": "2024-02-29T11:30:00+00:00", "year": 2024, "is_cancelled": False},
    {"meeting_key": 1300, "meeting_name": "Cancelled Grand Prix",
     "date_start": "2024-03-20T11:30:00+00:00", "year": 2024, "is_cancelled": True},
]

SESSIONS: Dict[int, List[Dict[str, Any]]] = {
    1229: [
        {"session_key": 9000, "session_name": "Practice 1", "meeting_key": 1229,
         "date_start": "2024-02-29T11:30:00+00:00", "is_cancelled": False},
        {"session_key": QUALI_KEY, "session_name": "Qualifying", "meeting_key": 1229,
         "date_start": "2024-03-01T15:00:00+00:00", "is_cancelled": False},
        {"session_key": RACE_KEY, "session_name": "Race", "meeting_key": 1229,
         "date_start": "2024-03-02T15:00:00+00:00", "is_cancelled": False},
    ],
    1230: [
        {"session_key": 9100, "session_name": "Qualifying", "meeting_key": 1230,
         "date_start": "2024-03-08T15:00:00+00:00", "is_cancelled": False},
    ],
}

DRIVERS: List[Dict[str, Any]] = [
    {"driver_number": 1, "name_acronym": "VER", "full_name": "MAX VERSTAPPEN",
     "team_name": "Red Bull Racing", "team_colour": "3671C6", "session_key": QUALI_KEY},
    {"driver_number": 4, "name_acronym": "NOR", "full_name": "LANDO NORRIS",
     "team_name": "McLaren", "team_colour": "FF8000", "session_key": QUALI_KEY},
    {"driver_number": 16, "name_acronym": "LEC", "full_name": "CHARLES LECLERC",
     "team_name": "Ferrari", "team_colour": "E8002D", "session_key": QUALI_KEY},
]

# (lap_number, duration, is_pit_out_lap, S1, S2, S3) before per-driver offset
_LAP_PLAN: List[Tuple[int, Any, bool]] = [
    (1, 105.0, True),
    (2, 90.5, False),
    (3, 90.2, False),
    (4, 100.0, False),
    (5, 104.0, True),
    (6, 89.9, False),
    (7, None, False),
]
_PACE = {1: 0.0, 4: -0.2, 16: 0.4}


def _iso(stamp: pd.Timestamp) -> str:
    return stamp.isoformat()


def make_laps() -> List[Dict[str, Any]]:
    """Lap records for the qualifying session in OpenF1's ``laps`` format."""
    rows: List[Dict[str, Any]] = []
    for driver in DRIVERS:
        number = driver["driver_number"]
        clock = SESSION_START
        for lap, duration, is_out in _LAP_PLAN:
            seconds = None if duration is None else round(duration + _PACE[number], 3)
            row: Dict[str, Any] = {
                "meeting_key": 1229,
                "session_key": QUALI_KEY,
                "driver_number": number,
                "lap_number": lap,
                "date_start": _iso(clock),
                "lap_duration": seconds,
                "is_pit_out_lap": is_out,
            }
            if seconds is None:
                row.update(duration_sector_1=None, duration_sector_2=None, duration_sector_3=None)
            else:
                s1 = round(seconds * 0.30, 3)
                s2 = round(seconds * 0.40, 3)
                row.update(
                    duration_sector_1=s1, duration_sector_2=s2,
                    duration_sector_3=round(seconds - s1 - s2, 3),
                )
            rows.append(row)
            clock = clock + pd.to_timedelta(seconds if seconds else 95.0, unit="s")
    return rows


def make_stints() -> List[Dict[str, Any]]:
    """One SOFT stint per driver covering laps 1-3 and a MEDIUM stint for laps 4-7."""
    stints = []
    for driver in DRIVERS:
        n = driver["driver_number"]
        stints.append({"session_key": QUALI_KEY, "driver_number": n, "stint_number": 1,
                       "compound": "SOFT", "lap_start": 1, "lap_end": 3, "tyre_age_at_start": 0})
        stints.append({"session_key": QUALI_KEY, "driver_number": n, "stint_number": 2,
                       "compound": "MEDIUM", "lap_start": 4, "lap_end": 7, "tyre_age_at_start": 2})
    return stints


def make_car_data(driver_number: int, start: pd.Timestamp, end: pd.Timestamp) -> List[Dict[str, Any]]:
    """Car-data records (about 3.7 Hz) between two instants, in OpenF1's format."""
    seconds = (end - start).total_seconds()
    samples = max(int(seconds / 0.27), 2)
    t = np.linspace(0.0, seconds, samples)
    phase = 2 * np.pi * t / seconds
    speed = 200 + 100 * np.sin(4 * phase) + driver_number
    rows = []
    for i in range(samples):
        pressing = bool(speed[i] < 120)
        rows.append({
            "session_key": QUALI_KEY, "driver_number": driver_number,
            "date": _iso(start + pd.to_timedelta(t[i], unit="s")),
            "speed": int(speed[i]), "throttle": 0 if pressing else 100,
            "brake": 100 if pressing else 0, "rpm": int(8000 + 20 * speed[i]),
            "n_gear": int(np.clip(speed[i] // 45, 1, 8)), "drs": 0,
        })
    return rows


def make_location(driver_number: int, start: pd.Timestamp, end: pd.Timestamp) -> List[Dict[str, Any]]:
    """Position records (about 3.7 Hz, offset 0.05 s from car data) tracing a loop."""
    seconds = (end - start).total_seconds()
    samples = max(int(seconds / 0.27), 2)
    t = np.linspace(0.0, seconds, samples) + 0.05
    angle = 2 * np.pi * t / seconds
    return [
        {
            "session_key": QUALI_KEY, "driver_number": driver_number,
            "date": _iso(start + pd.to_timedelta(t[i], unit="s")),
            "x": int(1000 * np.cos(angle[i])), "y": int(600 * np.sin(angle[i])), "z": 0,
        }
        for i in range(samples)
    ]


class FakeOpenF1:
    """Callable that stands in for ``openf1_loader._fetch``."""

    def __init__(self) -> None:
        self.with_location = True
        self.requests: List[str] = []
        self.responses: List[Tuple[int, str]] = []  # scripted responses, consumed first

    def script(self, *responses: Tuple[int, str]) -> None:
        """Queue responses (status, body) to return before normal behaviour."""
        self.responses.extend(responses)

    def count(self, endpoint: str) -> int:
        """Number of recorded requests to an endpoint."""
        return sum(1 for url in self.requests if f"/v1/{endpoint}" in url)

    def __call__(self, url: str) -> Tuple[int, str]:
        self.requests.append(url)
        if self.responses:
            return self.responses.pop(0)
        path, _, query = url.partition("?")
        endpoint = path.rsplit("/", 1)[-1]
        params: Dict[str, str] = {}
        for part in query.split("&") if query else []:
            match = re.match(r"^(date>=|date<=)(.*)$", part) or re.match(r"^([^=<>]+)=(.*)$", part)
            if match:
                params[match.group(1)] = unquote(match.group(2))
        return self._route(endpoint, params)

    def _route(self, endpoint: str, params: Dict[str, str]) -> Tuple[int, str]:
        data: List[Dict[str, Any]] = []
        if endpoint == "meetings":
            data = [m for m in MEETINGS if str(m["year"]) == params.get("year")]
        elif endpoint == "sessions":
            data = SESSIONS.get(int(params["meeting_key"]), [])
        elif endpoint == "drivers" and int(params["session_key"]) == QUALI_KEY:
            data = DRIVERS
        elif endpoint == "laps" and int(params["session_key"]) == QUALI_KEY:
            data = make_laps()
        elif endpoint == "stints" and int(params["session_key"]) == QUALI_KEY:
            data = make_stints()
        elif endpoint == "car_data":
            start = pd.Timestamp(params["date>="], tz="UTC")
            end = pd.Timestamp(params["date<="], tz="UTC")
            data = make_car_data(int(params["driver_number"]), start, end)
        elif endpoint == "location" and self.with_location:
            start = pd.Timestamp(params["date>="], tz="UTC")
            end = pd.Timestamp(params["date<="], tz="UTC")
            data = make_location(int(params["driver_number"]), start, end)
        if not data:
            return 404, json.dumps({"detail": "No results found."})
        return 200, json.dumps(data)
