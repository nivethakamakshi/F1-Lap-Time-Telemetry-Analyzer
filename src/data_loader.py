"""Session loading, caching and driver validation for every data source.

Three sources are supported (see ``config.DATA_SOURCES``):

* ``openf1`` - free historical data from 2023 onwards (default);
* ``fastf1`` - FastF1, which needs an F1TV Access subscription;
* ``demo``   - synthetic offline data.

This module converts the many failure modes of these back ends into two
descriptive exception types (:class:`SessionLoadError`,
:class:`InvalidDriverError`) so callers can show actionable messages.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import fastf1
import pandas as pd

import config
from src import demo_data, openf1_loader
from src.errors import InvalidDriverError, SessionLoadError

__all__ = [
    "InvalidDriverError",
    "SessionLoadError",
    "available_session_types",
    "describe_session",
    "enable_cache",
    "get_available_drivers",
    "get_driver_labels",
    "get_event_schedule",
    "list_grands_prix",
    "load_session",
    "resolve_session_code",
    "resolve_session_name",
    "resolve_source",
    "seasons_for",
    "validate_drivers",
]

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Sources and seasons
# --------------------------------------------------------------------------- #
def resolve_source(source: Optional[str] = None) -> str:
    """Normalise a data-source name, defaulting to ``config.DEFAULT_DATA_SOURCE``.

    Raises:
        SessionLoadError: If the source is unknown.
    """
    chosen = (source or config.DEFAULT_DATA_SOURCE).strip().lower()
    if chosen not in config.DATA_SOURCES:
        raise SessionLoadError(
            f"Unknown data source '{source}'. Choose one of: "
            f"{', '.join(config.DATA_SOURCES)}."
        )
    return chosen


def seasons_for(source: Optional[str] = None) -> List[int]:
    """Seasons (newest first) that a data source can provide."""
    chosen = resolve_source(source)
    if chosen == "demo":
        return [config.DEMO_SEASON]
    if chosen == "openf1":
        return [y for y in config.SEASONS if y >= config.OPENF1_FIRST_SEASON]
    return list(config.SEASONS)


# --------------------------------------------------------------------------- #
# FastF1 cache
# --------------------------------------------------------------------------- #
def enable_cache(cache_dir: Union[Path, str] = config.CACHE_DIR) -> Path:
    """Enable FastF1's on-disk cache so data is downloaded only once.

    Args:
        cache_dir: Directory used for cached API responses. Created if missing.

    Returns:
        The resolved cache directory.

    Raises:
        SessionLoadError: If the directory cannot be created.
    """
    path = Path(cache_dir)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SessionLoadError(
            f"Cannot create the FastF1 cache directory '{path}': {exc}. "
            "Set CACHE_DIR in config.py to a writable location."
        ) from exc
    configure = getattr(fastf1.Cache, "configure", None)
    if callable(configure):  # FastF1 >= 3.9
        configure(cache_dir=str(path))
    else:  # pragma: no cover - older FastF1 releases
        fastf1.Cache.enable_cache(str(path))
    try:
        fastf1.set_log_level(config.FASTF1_LOG_LEVEL)
    except Exception:  # pragma: no cover - log level is cosmetic
        logger.debug("Could not set the FastF1 log level.")
    return path


# --------------------------------------------------------------------------- #
# Session names
# --------------------------------------------------------------------------- #
def resolve_session_code(session_type: str) -> str:
    """Translate a session display name or code into a FastF1 identifier.

    Args:
        session_type: Display name (``"Race"``) or code (``"R"``), case-insensitive.

    Returns:
        The identifier such as ``"R"`` or ``"Q"``.

    Raises:
        SessionLoadError: If the session type is unknown.
    """
    if not isinstance(session_type, str) or not session_type.strip():
        raise SessionLoadError(
            "No session type given. Choose one of: "
            f"{', '.join(config.SESSION_TYPES)}."
        )
    key = session_type.strip()
    for name, code in config.SESSION_TYPES.items():
        if key.lower() == name.lower() or key.upper() == code:
            return code
    raise SessionLoadError(
        f"Unknown session type '{session_type}'. "
        f"Valid options: {', '.join(config.SESSION_TYPES)}."
    )


def resolve_session_name(session_type: str) -> str:
    """Translate a session display name or code into the display name (``"R"`` -> ``"Race"``)."""
    code = resolve_session_code(session_type)
    return next(name for name, value in config.SESSION_TYPES.items() if value == code)


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def get_event_schedule(year: int) -> pd.DataFrame:
    """Return the FastF1 race calendar (without testing events) for a season.

    Raises:
        SessionLoadError: If the season is unsupported or the schedule cannot be fetched.
    """
    if year not in config.SEASONS:
        raise SessionLoadError(
            f"Season {year} is not supported. Choose a year between "
            f"{config.FIRST_SUPPORTED_SEASON} and {config.LATEST_SEASON}."
        )
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except Exception as exc:
        raise SessionLoadError(
            f"Could not download the {year} event schedule ({exc}). "
            "Check your internet connection and try again."
        ) from exc
    if schedule is None or len(schedule) == 0:
        raise SessionLoadError(f"FastF1 returned an empty event schedule for {year}.")
    return schedule


def list_grands_prix(year: int, source: Optional[str] = None) -> List[Tuple[int, str]]:
    """List ``(round_number, event_name)`` pairs for a season, ordered by round."""
    chosen = resolve_source(source)
    if chosen == "demo":
        return demo_data.list_grands_prix()
    if chosen == "openf1":
        return openf1_loader.list_grands_prix(year)
    schedule = get_event_schedule(year)
    rounds = [
        (int(row["RoundNumber"]), str(row["EventName"]))
        for _, row in schedule.iterrows()
        if int(row["RoundNumber"]) > 0
    ]
    return sorted(rounds)


def available_session_types(
    year: int, round_number: int, source: Optional[str] = None
) -> List[str]:
    """Return the session display names that exist for a given Grand Prix.

    Raises:
        SessionLoadError: If the round does not exist in the season.
    """
    chosen = resolve_source(source)
    if chosen == "demo":
        return demo_data.available_session_types()
    if chosen == "openf1":
        return openf1_loader.available_session_types(year, round_number)

    schedule = get_event_schedule(year)
    rows = schedule[schedule["RoundNumber"] == round_number]
    if rows.empty:
        raise SessionLoadError(
            f"Round {round_number} does not exist in the {year} season."
        )
    row = rows.iloc[0]
    listed = {
        str(row[column]).strip().lower()
        for column in config.SESSION_NAME_COLUMNS
        if column in row.index and pd.notna(row[column])
    }
    matches = [name for name in config.SESSION_TYPES if name.lower() in listed]
    return matches or list(config.SESSION_TYPES)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_fastf1_session(
    year: int, round_number: int, code: str, label: str, load_telemetry: bool
) -> Any:
    enable_cache()
    try:
        session = fastf1.get_session(year, round_number, code)
    except Exception as exc:
        raise SessionLoadError(
            f"Could not find the session {label}: {exc}. "
            "Verify that the round exists and that this session type took place."
        ) from exc
    try:
        session.load(
            laps=True,
            telemetry=load_telemetry,
            weather=config.LOAD_WEATHER,
            messages=config.LOAD_RACE_CONTROL_MESSAGES,
        )
    except Exception as exc:
        raise SessionLoadError(
            f"Failed to load data for {label}: {exc}. The data may not be "
            "published yet, or the timing API may be unreachable. Try again later."
        ) from exc
    return session


def load_session(
    year: int,
    round_number: int,
    session_type: str,
    *,
    load_telemetry: bool = True,
    source: Optional[str] = None,
) -> Any:
    """Load a session with laps (telemetry is loaded up front by FastF1, on demand otherwise).

    Args:
        year: Season year.
        round_number: Round number within the season (1-based).
        session_type: Session display name or code.
        load_telemetry: FastF1 only - whether to download car telemetry too.
        source: ``"openf1"``, ``"fastf1"`` or ``"demo"``; defaults to
            ``config.DEFAULT_DATA_SOURCE``.

    Returns:
        A loaded session exposing ``laps``, ``results``, ``event`` and ``name``.

    Raises:
        SessionLoadError: If the session cannot be found, loaded, or has no laps.
    """
    chosen = resolve_source(source)
    code = resolve_session_code(session_type)
    name = resolve_session_name(session_type)
    label = f"{year} round {round_number} ({session_type})"

    if chosen == "fastf1":
        session = _load_fastf1_session(year, round_number, code, label, load_telemetry)
        hint = f" {config.AUTH_HELP}"
    elif chosen == "openf1":
        session = openf1_loader.load_session(year, round_number, name)
        hint = ""
    else:
        session = demo_data.load_session(name)
        hint = ""

    try:
        laps = session.laps
    except Exception as exc:
        raise SessionLoadError(
            f"No lap data is available for {label}. The data source finished "
            f"without loading any timing data ({exc}).{hint}"
        ) from exc
    if laps is None or len(laps) == 0:
        raise SessionLoadError(
            f"{label} contains no lap data. The session may not have taken "
            f"place yet, or the data has not been released.{hint}"
        )
    return session


# --------------------------------------------------------------------------- #
# Drivers
# --------------------------------------------------------------------------- #
def get_available_drivers(session: Any) -> List[str]:
    """Return the sorted driver abbreviations that recorded laps in the session."""
    laps = session.laps
    if "Driver" not in laps.columns:
        raise SessionLoadError("The session lap data has no 'Driver' column.")
    return sorted(str(d) for d in laps["Driver"].dropna().unique())


def get_driver_labels(session: Any) -> Dict[str, str]:
    """Map driver abbreviations to ``"ABC - Full Name"`` labels when available."""
    labels: Dict[str, str] = {d: d for d in get_available_drivers(session)}
    try:
        results = session.results
        for _, row in results.iterrows():
            abbreviation = str(row["Abbreviation"])
            full_name = str(row["FullName"]).strip()
            if abbreviation in labels and full_name and full_name.lower() != "nan":
                labels[abbreviation] = f"{abbreviation} - {full_name}"
    except Exception:
        logger.debug("Driver full names are unavailable; using abbreviations.")
    return labels


def validate_drivers(session: Any, drivers: Sequence[str]) -> List[str]:
    """Check requested drivers against the session and normalise their codes.

    Args:
        session: A loaded session.
        drivers: Driver abbreviations (case-insensitive).

    Returns:
        The canonical abbreviations, in the order requested.

    Raises:
        InvalidDriverError: If a driver has no laps in the session or the same
            driver is requested twice.
    """
    available = get_available_drivers(session)
    lookup = {code.upper(): code for code in available}
    resolved: List[str] = []
    for driver in drivers:
        key = str(driver).strip().upper()
        if key not in lookup:
            raise InvalidDriverError(
                f"Driver '{driver}' has no laps in this session. "
                f"Available drivers: {', '.join(available)}."
            )
        resolved.append(lookup[key])
    if len(set(resolved)) != len(resolved):
        raise InvalidDriverError("Select two different drivers to compare.")
    return resolved


def describe_session(session: Any) -> str:
    """Build a short human-readable title such as ``"2024 Monaco Grand Prix - Qualifying"``."""
    try:
        event = session.event
        year = pd.Timestamp(event["EventDate"]).year
        return f"{year} {event['EventName']} - {session.name}"
    except Exception:
        return "F1 session"
