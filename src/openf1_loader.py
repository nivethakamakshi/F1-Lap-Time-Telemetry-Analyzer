"""OpenF1 data source: free historical lap and car data (2023 onwards).

OpenF1 (https://openf1.org) serves historical data without an account or API
key. This module converts its JSON endpoints into the FastF1-like containers of
:mod:`src.session_models`, so the rest of the application cannot tell the
sources apart.

Differences from FastF1 that are handled here:

* Round numbers are positional: the Nth non-testing, non-cancelled meeting of
  the season, ordered by start date.
* OpenF1 has no "deleted lap" flag, so ``Deleted`` is always False.
* OpenF1 has no pit-in timestamp; an in-lap is a lap directly followed by a
  pit-out lap of the same driver.
* ``IsAccurate`` is derived: a timed lap that is neither an in-lap nor an out-lap.
* Car data has no distance channel; it is integrated from speed
  (see :meth:`src.session_models.CarData.add_distance`).
* Lap start times are approximate, so telemetry windows can be off by a
  fraction of a second.

Responses for finished sessions never change, so they are cached on disk.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import pandas as pd

import config
from src.errors import SessionLoadError
from src.session_models import Laps, SimpleSession, register_provider

logger = logging.getLogger(__name__)

_ZERO = pd.Timedelta(0)
_CAR_DATA_COLUMNS = {
    "speed": "Speed",
    "throttle": "Throttle",
    "brake": "Brake",
    "rpm": "RPM",
    "n_gear": "nGear",
}


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
def _fetch(url: str) -> Tuple[int, str]:
    """Perform one HTTP GET and return ``(status_code, body)``.

    This is the only function that touches the network, so tests replace it.

    Raises:
        SessionLoadError: If the server cannot be reached at all.
    """
    request = urllib.request.Request(
        url,
        headers={"User-Agent": config.OPENF1_USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=config.OPENF1_TIMEOUT_S) as response:
            return int(response.status), response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SessionLoadError(
            f"Could not reach OpenF1 ({exc}). Check your internet connection, "
            "or switch the data source to 'Demo' to work offline."
        ) from exc


def _build_url(path: str, params: Dict[str, Any]) -> str:
    """Build a query URL. Filter operators such as ``date>=`` stay unescaped, as OpenF1 expects."""
    query = "&".join(
        f"{key}{'' if key.endswith(('>=', '<=', '>', '<')) else '='}"
        f"{quote(str(value), safe=':.-_')}"
        for key, value in params.items()
    )
    return f"{config.OPENF1_BASE_URL}/{path}" + (f"?{query}" if query else "")


def _cache_file(url: str) -> Path:
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return config.CACHE_DIR / config.OPENF1_CACHE_SUBDIR / f"{digest}.json"


def _read_cache(url: str) -> Optional[List[Dict[str, Any]]]:
    path = _cache_file(url)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_cache(url: str, rows: List[Dict[str, Any]]) -> None:
    path = _cache_file(url)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows), encoding="utf-8")
    except OSError:
        logger.debug("Could not write the OpenF1 cache file %s", path)


def _request_with_retries(url: str) -> Tuple[int, str]:
    """GET ``url``, retrying rate-limit and server errors with a growing delay."""
    status, body = 0, ""
    for attempt in range(1, config.OPENF1_MAX_RETRIES + 1):
        status, body = _fetch(url)
        if status not in config.OPENF1_RETRY_STATUS_CODES:
            return status, body
        time.sleep(config.OPENF1_RETRY_BACKOFF_S * attempt)
    return status, body


def _get_json(path: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fetch one OpenF1 endpoint as a list of records (empty if nothing matches).

    Raises:
        SessionLoadError: On network failure, rate limiting that persists after
            retries, or an unreadable response.
    """
    url = _build_url(path, params)
    cached = _read_cache(url)
    if cached is not None:
        return cached

    status, body = _request_with_retries(url)
    if status == 404:
        return []
    if status == 429:
        raise SessionLoadError(
            "OpenF1 is rate-limiting requests (HTTP 429). Wait a minute and try "
            "again; already-downloaded data is cached, so repeating is cheap."
        )
    if status != 200:
        raise SessionLoadError(
            f"OpenF1 returned HTTP {status} for '{path}': {body[:200]}"
        )
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise SessionLoadError(f"OpenF1 sent an unreadable response for '{path}'.") from exc
    if isinstance(data, dict):
        detail = str(data.get("detail", data))
        if "no results" in detail.lower():
            return []
        raise SessionLoadError(f"OpenF1 rejected the request for '{path}': {detail}")
    if data:
        _write_cache(url, data)
    return data


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def get_meetings(year: int) -> List[Dict[str, Any]]:
    """Return the season's race weekends in chronological order.

    Testing events and cancelled weekends are excluded.

    Raises:
        SessionLoadError: If the season is before OpenF1's first season or empty.
    """
    if year < config.OPENF1_FIRST_SEASON:
        raise SessionLoadError(
            f"OpenF1 only has data from {config.OPENF1_FIRST_SEASON} onwards "
            f"(requested {year}). Choose a later season."
        )
    rows = _get_json("meetings", {"year": year})
    keep = [
        m
        for m in rows
        if not m.get("is_cancelled")
        and config.OPENF1_TESTING_KEYWORD not in str(m.get("meeting_name", "")).lower()
    ]
    if not keep:
        raise SessionLoadError(f"OpenF1 has no race weekends for {year} yet.")
    return sorted(keep, key=lambda m: str(m["date_start"]))


def list_grands_prix(year: int) -> List[Tuple[int, str]]:
    """List ``(round_number, meeting_name)`` pairs for a season."""
    return [(i, str(m["meeting_name"])) for i, m in enumerate(get_meetings(year), start=1)]


def _meeting_for_round(year: int, round_number: int) -> Dict[str, Any]:
    meetings = get_meetings(year)
    if not 1 <= round_number <= len(meetings):
        raise SessionLoadError(
            f"Round {round_number} does not exist in the {year} season "
            f"(OpenF1 lists {len(meetings)} race weekends)."
        )
    return meetings[round_number - 1]


def _sessions_for_meeting(meeting_key: int) -> List[Dict[str, Any]]:
    rows = _get_json("sessions", {"meeting_key": meeting_key})
    return [s for s in rows if not s.get("is_cancelled")]


def available_session_types(year: int, round_number: int) -> List[str]:
    """Return the session display names held at a Grand Prix weekend.

    Raises:
        SessionLoadError: If OpenF1 lists no recognisable sessions for it.
    """
    meeting = _meeting_for_round(year, round_number)
    present = {str(s.get("session_name", "")).lower() for s in _sessions_for_meeting(meeting["meeting_key"])}
    names = [name for name in config.SESSION_TYPES if name.lower() in present]
    if not names:
        raise SessionLoadError(
            f"OpenF1 lists no sessions for round {round_number} of {year} yet."
        )
    return names


# --------------------------------------------------------------------------- #
# Laps
# --------------------------------------------------------------------------- #
def _to_timedelta(seconds: Any) -> pd.Timedelta:
    if seconds is None or pd.isna(seconds):
        return pd.NaT
    return pd.to_timedelta(float(seconds), unit="s")


def _to_utc(value: Any) -> pd.Timestamp:
    if value is None or pd.isna(value):
        return pd.NaT
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _format_query_time(stamp: pd.Timestamp) -> str:
    """Format a UTC timestamp the way OpenF1 date filters accept it (no offset)."""
    return _to_utc(stamp).strftime("%Y-%m-%dT%H:%M:%S.%f")


def _stint_lookup(stints: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    by_driver: Dict[int, List[Dict[str, Any]]] = {}
    for stint in stints:
        by_driver.setdefault(int(stint["driver_number"]), []).append(stint)
    return by_driver


def _tyre_info(stints: List[Dict[str, Any]], lap_number: int) -> Tuple[Optional[str], float, float]:
    """Return ``(compound, stint_number, tyre_life)`` for a lap, NaN if unknown."""
    for stint in stints:
        start = stint.get("lap_start")
        end = stint.get("lap_end")
        if start is None or lap_number < int(start):
            continue
        if end is not None and lap_number > int(end):
            continue
        age = int(stint.get("tyre_age_at_start") or 0)
        compound = stint.get("compound")
        number = stint.get("stint_number")
        return (
            str(compound) if compound else None,
            float(number) if number is not None else float("nan"),
            float(age + lap_number - int(start) + 1),
        )
    return None, float("nan"), float("nan")


def build_laps_frame(
    lap_rows: List[Dict[str, Any]],
    drivers: List[Dict[str, Any]],
    stints: List[Dict[str, Any]],
    provider_key: str,
) -> Laps:
    """Convert OpenF1 ``laps`` records into a FastF1-style :class:`Laps` table."""
    codes = {
        int(d["driver_number"]): str(d["name_acronym"])
        for d in drivers
        if d.get("name_acronym") is not None
    }
    stints_by_driver = _stint_lookup(stints)
    pit_out: Set[Tuple[int, int]] = {
        (int(r["driver_number"]), int(r["lap_number"]))
        for r in lap_rows
        if r.get("is_pit_out_lap")
    }

    rows: List[Dict[str, Any]] = []
    for r in lap_rows:
        number = int(r["driver_number"])
        code = codes.get(number)
        if code is None:
            continue
        lap_number = int(r["lap_number"])
        is_out = (number, lap_number) in pit_out
        is_in = (number, lap_number + 1) in pit_out
        duration = r.get("lap_duration")
        start = _to_utc(r.get("date_start"))
        end = (
            start + pd.to_timedelta(float(duration), unit="s")
            if duration is not None and not pd.isna(start)
            else pd.NaT
        )
        compound, stint_number, tyre_life = _tyre_info(
            stints_by_driver.get(number, []), lap_number
        )
        rows.append(
            {
                "Driver": code,
                "DriverNumber": number,
                "LapNumber": float(lap_number),
                "LapTime": _to_timedelta(duration),
                "Sector1Time": _to_timedelta(r.get("duration_sector_1")),
                "Sector2Time": _to_timedelta(r.get("duration_sector_2")),
                "Sector3Time": _to_timedelta(r.get("duration_sector_3")),
                "PitOutTime": _ZERO if is_out else pd.NaT,
                "PitInTime": _ZERO if is_in else pd.NaT,
                "Deleted": False,
                "IsAccurate": bool(duration is not None and not is_out and not is_in),
                "Compound": compound,
                "Stint": stint_number,
                "TyreLife": tyre_life,
                "LapStartDate": start,
                "LapEndDate": end,
                "ProviderKey": provider_key,
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    return Laps(frame)


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
def _make_provider(session_key: int) -> Any:
    """Create the function that downloads car data for a single lap."""

    def provider(lap: Any) -> pd.DataFrame:
        start, end = lap["LapStartDate"], lap["LapEndDate"]
        if pd.isna(start) or pd.isna(end):
            raise RuntimeError(
                "This lap has no start time in OpenF1, so telemetry cannot be requested."
            )
        padding = pd.to_timedelta(config.OPENF1_LAP_PADDING_S, unit="s")
        rows = _get_json(
            "car_data",
            {
                "session_key": session_key,
                "driver_number": int(lap["DriverNumber"]),
                "date>=": _format_query_time(start - padding),
                "date<=": _format_query_time(end + padding),
            },
        )
        if not rows:
            raise RuntimeError("OpenF1 has no car data for this lap.")
        frame = pd.DataFrame(rows).rename(columns=_CAR_DATA_COLUMNS)
        frame["Date"] = pd.to_datetime(frame["date"], utc=True, format="ISO8601")
        if "Brake" in frame.columns:
            frame["Brake"] = frame["Brake"].astype("float64") > 0
        keep = ["Date"] + [c for c in _CAR_DATA_COLUMNS.values() if c in frame.columns]
        car = frame[keep].sort_values("Date").reset_index(drop=True)
        return _add_position(car, session_key, lap, padding, start, end)

    return provider


def _add_position(
    car: pd.DataFrame,
    session_key: int,
    lap: Any,
    padding: pd.Timedelta,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Attach track position (``X``, ``Y``) to car data, if OpenF1 has it.

    Each car-data sample is joined to the *nearest* position sample within
    ``config.POSITION_MATCH_TOLERANCE_S`` - nothing is interpolated. If position
    data cannot be fetched, the car data is returned unchanged (the track map is
    simply unavailable).
    """
    try:
        rows = _get_json(
            "location",
            {
                "session_key": session_key,
                "driver_number": int(lap["DriverNumber"]),
                "date>=": _format_query_time(start - padding),
                "date<=": _format_query_time(end + padding),
            },
        )
    except SessionLoadError:
        logger.debug("Position data unavailable for this lap; skipping the track map.")
        return car
    if not rows:
        return car
    position = pd.DataFrame(rows)
    position["Date"] = pd.to_datetime(position["date"], utc=True, format="ISO8601")
    position = position.rename(columns={"x": "X", "y": "Y"})[["Date", "X", "Y"]].sort_values("Date")
    return pd.merge_asof(
        car,
        position,
        on="Date",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=config.POSITION_MATCH_TOLERANCE_S),
    )


# --------------------------------------------------------------------------- #
# Session
# --------------------------------------------------------------------------- #
def load_session(year: int, round_number: int, session_name: str) -> SimpleSession:
    """Load one session's laps from OpenF1 (telemetry is fetched later, per lap).

    Args:
        year: Season (2023 or later).
        round_number: Positional round number (see :func:`list_grands_prix`).
        session_name: Session display name, e.g. ``"Qualifying"``.

    Raises:
        SessionLoadError: If the session does not exist, has no laps, or the
            API cannot be reached.
    """
    meeting = _meeting_for_round(year, round_number)
    sessions = _sessions_for_meeting(meeting["meeting_key"])
    match = next(
        (s for s in sessions if str(s.get("session_name", "")).lower() == session_name.lower()),
        None,
    )
    if match is None:
        listed = ", ".join(sorted(str(s.get("session_name")) for s in sessions)) or "none"
        raise SessionLoadError(
            f"The {meeting['meeting_name']} {year} has no '{session_name}' session "
            f"in OpenF1. Sessions listed: {listed}."
        )

    session_key = int(match["session_key"])
    lap_rows = _get_json("laps", {"session_key": session_key})
    if not lap_rows:
        raise SessionLoadError(
            f"OpenF1 has no lap data for {meeting['meeting_name']} {year} "
            f"({session_name}) yet. Recent sessions can take a while to appear."
        )
    drivers = _get_json("drivers", {"session_key": session_key})
    stints = _get_json("stints", {"session_key": session_key})

    provider_key = f"openf1:{session_key}"
    register_provider(provider_key, _make_provider(session_key))
    laps = build_laps_frame(lap_rows, drivers, stints, provider_key)

    results = pd.DataFrame(
        [
            {
                "Abbreviation": str(d["name_acronym"]),
                "FullName": str(d.get("full_name") or d["name_acronym"]).title(),
                "TeamName": str(d.get("team_name") or ""),
                "TeamColour": d.get("team_colour"),
            }
            for d in drivers
            if d.get("name_acronym") is not None
        ]
    )
    return SimpleSession(
        laps=laps,
        results=results,
        name=str(match["session_name"]),
        event_name=str(meeting["meeting_name"]),
        event_date=_to_utc(match.get("date_start") or meeting["date_start"]),
    )
