"""Demo data source: synthetic sessions that work fully offline.

Everything here is **invented**: the drivers are fictional, and lap times,
sector times and telemetry are generated from a seeded random generator, so
they are identical on every run. The demo exists to let you explore the
dashboard, run the notebook and test the code without any account or internet.
It must never be mistaken for real racing data.
"""

from __future__ import annotations

import zlib
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config
from src.errors import SessionLoadError
from src.session_models import Laps, SimpleSession, register_provider

PROVIDER_KEY = "demo"
EVENT_NAME = "Demo Grand Prix (synthetic data)"
SESSIONS = ("Qualifying", "Race")

# code -> (full name, pace offset in s/lap, S1 bias, S2 bias); smaller offset = faster
TEAMS: Dict[str, Tuple[str, str]] = {  # code -> (team name, team colour); two invented teams
    "ALP": ("Vortex Racing", "#00C2FF"),
    "CHA": ("Vortex Racing", "#00C2FF"),
    "BET": ("Nimbus GP", "#FF3D71"),
    "DEL": ("Nimbus GP", "#FF3D71"),
}
DRIVERS: Dict[str, Tuple[str, float, float, float]] = {
    "ALP": ("Alpha Driver", 0.00, 0.000, 0.000),
    "BET": ("Beta Driver", 0.35, 0.004, -0.004),
    "CHA": ("Charlie Driver", 0.70, -0.003, 0.003),
    "DEL": ("Delta Driver", 1.10, 0.002, 0.002),
}
DRIVER_NUMBERS = {code: index for index, code in enumerate(DRIVERS, start=1)}

QUALIFYING_PLAN = ["out", "push", "push", "in", "out", "push", "push", "in"]
RACE_LAPS = 24
RACE_PIT_LAP = 12
QUALIFYING_BASE_S = 88.0
RACE_BASE_S = 92.0
TYRE_DEGRADATION_S_PER_LAP = 0.04
DELETED_LAP = ("BET", 3)  # a quick lap removed for "track limits" in qualifying
_BASE_DATE = pd.Timestamp("2024-01-01T12:00:00", tz="UTC")
_GEAR_EDGES = np.array([0.0, 75.0, 110.0, 150.0, 190.0, 230.0, 270.0, 305.0, 400.0])


def list_grands_prix() -> List[Tuple[int, str]]:
    """The demo calendar has a single event."""
    return [(1, EVENT_NAME)]


def available_session_types() -> List[str]:
    """Session display names offered by the demo."""
    return list(SESSIONS)


def _lap_seconds(rng: np.random.Generator, session: str, code: str, lap: int, kind: str) -> float:
    offset = DRIVERS[code][1]
    if session == "Qualifying":
        base = QUALIFYING_BASE_S + offset + rng.normal(0.0, 0.25)
        if kind == "out":
            return base + 14.0 + rng.normal(0.0, 0.5)
        if kind == "in":
            return base + 10.0 + rng.normal(0.0, 0.5)
        if (code, lap) == DELETED_LAP:
            return QUALIFYING_BASE_S + offset - 0.6
        return base
    stint_lap = lap if lap <= RACE_PIT_LAP else lap - RACE_PIT_LAP
    base = RACE_BASE_S + offset + TYRE_DEGRADATION_S_PER_LAP * stint_lap + rng.normal(0.0, 0.3)
    if lap == 1:
        return base + 4.5
    if kind == "in":
        return base + 3.5
    if kind == "out":
        return base + 19.0
    return base


def _plan(session: str) -> List[str]:
    if session == "Qualifying":
        return list(QUALIFYING_PLAN)
    plan = ["push"] * RACE_LAPS
    plan[RACE_PIT_LAP - 1] = "in"
    plan[RACE_PIT_LAP] = "out"
    return plan


def build_laps(session: str) -> Laps:
    """Generate the laps table for a demo session (deterministic)."""
    rows: List[Dict[str, Any]] = []
    for code, (_, _, bias1, bias2) in DRIVERS.items():
        rng = np.random.default_rng(zlib.crc32(f"{session}-{code}".encode()))
        stint = 1.0
        for lap, kind in enumerate(_plan(session), start=1):
            seconds = _lap_seconds(rng, session, code, lap, kind)
            s1 = round(seconds * (0.29 + bias1), 3)
            s2 = round(seconds * (0.41 + bias2), 3)
            s3 = round(seconds - s1 - s2, 3)
            if kind == "out" and lap > 1:
                stint += 1.0
            if session == "Race":
                compound = "SOFT" if lap <= RACE_PIT_LAP else "HARD"
            else:
                compound = "SOFT"
            rows.append(
                {
                    "Driver": code,
                    "DriverNumber": DRIVER_NUMBERS[code],
                    "LapNumber": float(lap),
                    "LapTime": pd.to_timedelta(seconds, unit="s"),
                    "Sector1Time": pd.to_timedelta(s1, unit="s"),
                    "Sector2Time": pd.to_timedelta(s2, unit="s"),
                    "Sector3Time": pd.to_timedelta(s3, unit="s"),
                    "PitOutTime": pd.Timedelta(0) if kind == "out" else pd.NaT,
                    "PitInTime": pd.Timedelta(0) if kind == "in" else pd.NaT,
                    "Deleted": (code, lap) == DELETED_LAP and session == "Qualifying",
                    "IsAccurate": kind == "push",
                    "Compound": compound,
                    "Stint": stint,
                    "TyreLife": float(lap if kind != "out" else 1),
                    "ProviderKey": PROVIDER_KEY,
                }
            )
    return Laps(pd.DataFrame(rows))


def _synthetic_car_data(lap: Any) -> pd.DataFrame:
    """Create a plausible, deterministic car-data trace for one lap."""
    code, number = str(lap["Driver"]), int(lap["LapNumber"])
    seconds = float(pd.Timedelta(lap["LapTime"]).total_seconds())
    rng = np.random.default_rng(zlib.crc32(f"car-{code}-{number}".encode()))

    samples = max(int(seconds / config.DEMO_SAMPLE_PERIOD_S), 50)
    t = np.linspace(0.0, seconds, samples)
    phase = 2.0 * np.pi * t / seconds
    pace_bonus = -3.0 * DRIVERS[code][1]
    speed = (
        195.0
        + 105.0 * np.sin(4.0 * phase + 0.6)
        + 28.0 * np.sin(9.0 * phase + 1.1)
        + pace_bonus
        + rng.normal(0.0, 1.2, samples)
    )
    speed = np.clip(speed, 55.0, 335.0)
    accel = np.gradient(speed, t)  # km/h per second
    brake = accel < -30.0
    throttle = np.where(brake, 0.0, np.clip(55.0 + 1.6 * accel, 0.0, 100.0)).round()

    gear_index = np.clip(np.digitize(speed, _GEAR_EDGES[1:-1]), 0, 7)
    low, high = _GEAR_EDGES[gear_index], _GEAR_EDGES[gear_index + 1]
    rpm = 7500.0 + 4500.0 * (speed - low) / (high - low)

    # Position: a closed, kidney-shaped invented circuit traced at the car's progress along the lap
    progress = np.cumsum(speed) / np.sum(speed)
    angle = 2.0 * np.pi * progress
    track_x = 1000.0 * np.cos(angle) + 260.0 * np.cos(3.0 * angle)
    track_y = 640.0 * np.sin(angle) + 190.0 * np.sin(2.0 * angle)

    return pd.DataFrame(
        {
            "Date": _BASE_DATE + pd.to_timedelta(t, unit="s"),
            "X": track_x,
            "Y": track_y,
            "Speed": speed,
            "Throttle": throttle,
            "Brake": brake,
            "RPM": rpm,
            "nGear": (gear_index + 1).astype("float64"),
        }
    )


def load_session(session_name: str) -> SimpleSession:
    """Build a synthetic session.

    Raises:
        SessionLoadError: If ``session_name`` is not offered by the demo.
    """
    if session_name not in SESSIONS:
        raise SessionLoadError(
            f"The demo data only has these sessions: {', '.join(SESSIONS)} "
            f"(requested '{session_name}')."
        )
    register_provider(PROVIDER_KEY, _synthetic_car_data)
    results = pd.DataFrame(
        [
            {
                "Abbreviation": c,
                "FullName": v[0],
                "TeamName": TEAMS[c][0],
                "TeamColour": TEAMS[c][1],
            }
            for c, v in DRIVERS.items()
        ]
    )
    return SimpleSession(
        laps=build_laps(session_name),
        results=results,
        name=session_name,
        event_name=EVENT_NAME,
        event_date=pd.Timestamp(f"{config.DEMO_SEASON}-06-01"),
    )
