"""Offline test doubles that mimic the parts of FastF1 used by the analyzer.

Nothing here touches the network. The fake laps frame contains hand-picked
values so tests can assert exact results:

* VER laps 1-8: lap 1 is an out lap, lap 5 (89.9 s) is deleted, lap 7 is an in
  lap and lap 8 has no time.
* NOR laps 1-8: lap 1 is an out lap and lap 7 an in lap; ``Deleted`` is ``None``
  (as in older FastF1 data) rather than ``False``.
* LEC laps 1-3: a third driver so driver pickers have something to choose from.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pandas as pd

VER_TIMES: List[Optional[float]] = [92.0, 90.5, 90.2, 90.8, 89.9, 90.3, 95.0, None]
VER_DELETED: List[Any] = [False, False, False, False, True, False, False, False]
VER_ACCURATE: List[bool] = [False, True, True, False, True, True, False, False]

NOR_TIMES: List[Optional[float]] = [91.8, 90.6, 90.1, 90.7, 90.2, 90.0, 94.0, 90.9]
NOR_DELETED: List[Any] = [None] * 8
NOR_ACCURATE: List[bool] = [False, True, True, True, True, True, False, True]

LEC_TIMES: List[Optional[float]] = [93.0, 90.9, 91.3]

PIT_OUT_LAP = 1
PIT_IN_LAP = 7
SECONDS_PER_LAP_OFFSET = 100.0


class FakeCarData(pd.DataFrame):
    """DataFrame with the ``add_distance`` method of FastF1 telemetry."""

    @property
    def _constructor(self) -> type:
        return FakeCarData

    def add_distance(self) -> "FakeCarData":
        """Distance is pre-computed in the fake data."""
        return self


def make_car_frame(seed: int, samples: int = 200, track_length_m: float = 5000.0) -> pd.DataFrame:
    """Create a plausible single-lap car-data frame (Distance, Speed, Throttle, Brake, RPM, nGear)."""
    rng = np.random.default_rng(seed)
    distance = np.linspace(0.0, track_length_m + (seed % 7), samples)
    phase = distance / track_length_m * 4 * np.pi
    speed = 220 + 90 * np.sin(phase) + rng.normal(0, 1, samples)
    throttle = np.clip(50 + 60 * np.sin(phase + 0.5), 0, 100).round()
    gear = np.clip(np.digitize(speed, [100, 140, 180, 220, 260, 290, 310]) + 1, 1, 8)
    return pd.DataFrame(
        {
            "Distance": distance,
            "Speed": speed,
            "Throttle": throttle,
            "Brake": throttle < 5,
            "RPM": 9000 + 2500 * np.sin(phase),
            "nGear": gear.astype(float),
        }
    )


class FakeLap(pd.Series):
    """A single lap row that can return fake car data."""

    @property
    def _constructor(self) -> type:
        return FakeLap

    def get_car_data(self, **kwargs: Any) -> FakeCarData:
        """Return fake car data, or raise if the lap is flagged as having none."""
        if not self.get("HasTelemetry", True):
            raise RuntimeError("No telemetry available for this session")
        seed = int(self["LapNumber"]) * 13 + sum(ord(c) for c in str(self["Driver"]))
        return FakeCarData(make_car_frame(seed))


class FakeLaps(pd.DataFrame):
    """Laps DataFrame whose rows are :class:`FakeLap` objects."""

    @property
    def _constructor(self) -> type:
        return FakeLaps

    @property
    def _constructor_sliced(self) -> type:
        return FakeLap


def _td(seconds: Optional[float]) -> pd.Timedelta:
    return pd.NaT if seconds is None else pd.to_timedelta(seconds, unit="s")


def _driver_rows(
    driver: str,
    times: List[Optional[float]],
    deleted: List[Any],
    accurate: List[bool],
    s1_bias: float,
    has_telemetry: bool,
    pit: bool,
) -> List[dict]:
    rows = []
    for index, total in enumerate(times):
        lap_number = index + 1
        if total is None:
            s1 = s2 = s3 = None
        else:
            s1 = round(total * 0.30 + s1_bias, 3)
            s2 = round(total * 0.40, 3)
            s3 = round(total - s1 - s2, 3)
        rows.append(
            {
                "Driver": driver,
                "LapNumber": float(lap_number),
                "LapTime": _td(total),
                "Sector1Time": _td(s1),
                "Sector2Time": _td(s2),
                "Sector3Time": _td(s3),
                "PitOutTime": _td(5.0) if pit and lap_number == PIT_OUT_LAP else pd.NaT,
                "PitInTime": _td(SECONDS_PER_LAP_OFFSET * lap_number)
                if pit and lap_number == PIT_IN_LAP
                else pd.NaT,
                "Deleted": deleted[index],
                "IsAccurate": accurate[index],
                "Compound": "SOFT",
                "Stint": 1.0,
                "TyreLife": float(lap_number),
                "HasTelemetry": has_telemetry,
            }
        )
    return rows


def make_laps_frame(has_telemetry: bool = True) -> FakeLaps:
    """Build the three-driver fake laps table described in the module docstring."""
    rows: List[dict] = []
    rows += _driver_rows("VER", VER_TIMES, VER_DELETED, VER_ACCURATE, 0.0, has_telemetry, True)
    rows += _driver_rows("NOR", NOR_TIMES, NOR_DELETED, NOR_ACCURATE, 0.05, has_telemetry, True)
    rows += _driver_rows(
        "LEC", LEC_TIMES, [False] * 3, [True] * 3, 0.0, has_telemetry, False
    )
    return FakeLaps(rows)


class FakeSession:
    """Minimal stand-in for ``fastf1.core.Session``."""

    def __init__(
        self,
        laps: Optional[pd.DataFrame] = None,
        *,
        name: str = "Qualifying",
        load_error: Optional[Exception] = None,
        laps_error: Optional[Exception] = None,
    ) -> None:
        self._laps = make_laps_frame() if laps is None else laps
        self.name = name
        self.load_error = load_error
        self.laps_error = laps_error
        self.loaded = False
        self.load_kwargs: dict = {}
        self.event = pd.Series(
            {"EventName": "Test Grand Prix", "EventDate": pd.Timestamp("2024-05-26")}
        )
        self.results = pd.DataFrame(
            {
                "Abbreviation": ["VER", "NOR", "LEC"],
                "FullName": ["Max Verstappen", "Lando Norris", "Charles Leclerc"],
            }
        )

    def load(self, **kwargs: Any) -> None:
        """Record load arguments or raise the configured error."""
        if self.load_error is not None:
            raise self.load_error
        self.load_kwargs = kwargs
        self.loaded = True

    @property
    def laps(self) -> pd.DataFrame:
        """Laps are only available once the session is loaded."""
        if self.laps_error is not None:
            raise self.laps_error
        if not self.loaded:
            raise RuntimeError("Session data has not been loaded")
        return self._laps


def make_event_schedule() -> pd.DataFrame:
    """Two-round schedule: a normal weekend and a sprint weekend, plus a testing row."""
    return pd.DataFrame(
        {
            "RoundNumber": [0, 1, 2],
            "EventName": ["Pre-Season Testing", "Test Grand Prix", "Sprint Grand Prix"],
            "Session1": ["Practice 1", "Practice 1", "Practice 1"],
            "Session2": ["Practice 2", "Practice 2", "Sprint Qualifying"],
            "Session3": ["Practice 3", "Practice 3", "Sprint"],
            "Session4": [None, "Qualifying", "Qualifying"],
            "Session5": [None, "Race", "Race"],
        }
    )
