"""Project-wide configuration for the F1 Lap Time and Telemetry Analyzer.

Every tunable value used by the application lives here so that no other module
needs hard-coded magic numbers. Edit this file to change cache locations,
available seasons, plot styling, thresholds or telemetry channel definitions.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
CACHE_DIR: Path = PROJECT_ROOT / "cache"
PLOTS_DIR: Path = PROJECT_ROOT / "outputs" / "plots"

# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
APP_TITLE: str = "F1 Lap Time & Telemetry Analyzer"
APP_ICON: str = "🏎️"
MAX_CACHED_SESSIONS: int = 3
SCHEDULE_CACHE_TTL_SECONDS: int = 3600

# --------------------------------------------------------------------------- #
# FastF1 / API settings
# --------------------------------------------------------------------------- #
FASTF1_LOG_LEVEL: str = "WARNING"
AUTH_HELP: str = (
    "FastF1 3.9+ downloads timing and telemetry through a Formula 1 (F1TV) account. "
    "Sign in once with `python -m fastf1 auth f1tv --authenticate`, or set the "
    "F1_USERNAME and F1_PASSWORD environment variables, then try again."
)
LOAD_WEATHER: bool = False
LOAD_RACE_CONTROL_MESSAGES: bool = False

# --------------------------------------------------------------------------- #
# Data sources
# --------------------------------------------------------------------------- #
DATA_SOURCES: Dict[str, str] = {
    "openf1": "OpenF1 (free, 2023 onwards)",
    "fastf1": "FastF1 (needs an F1TV Access subscription, 2018 onwards)",
    "demo": "Demo (synthetic data, works offline)",
}
DEFAULT_DATA_SOURCE: str = "openf1"
DEMO_SEASON: int = 2024
DEMO_SAMPLE_PERIOD_S: float = 0.27  # about 3.7 Hz, like real car data

# OpenF1 (https://openf1.org) - historical data is free and needs no key
OPENF1_BASE_URL: str = "https://api.openf1.org/v1"
OPENF1_FIRST_SEASON: int = 2023
OPENF1_TIMEOUT_S: float = 60.0
OPENF1_MAX_RETRIES: int = 5
OPENF1_RETRY_BACKOFF_S: float = 2.0
OPENF1_RETRY_STATUS_CODES: Tuple[int, ...] = (429, 500, 502, 503, 504)
OPENF1_CACHE_SUBDIR: str = "openf1"
OPENF1_USER_AGENT: str = "f1-lap-telemetry-analyzer/1.0"
OPENF1_LAP_PADDING_S: float = 0.0  # extra seconds requested around each lap's telemetry
OPENF1_TESTING_KEYWORD: str = "test"  # meetings whose name contains this are not races

# --------------------------------------------------------------------------- #
# Seasons
# --------------------------------------------------------------------------- #
FIRST_SUPPORTED_SEASON: int = 2018  # FastF1 telemetry starts in 2018
LATEST_SEASON: int = date.today().year
SEASONS: List[int] = list(range(LATEST_SEASON, FIRST_SUPPORTED_SEASON - 1, -1))
DEFAULT_SEASON: int = 2024 if 2024 in SEASONS else SEASONS[0]

# --------------------------------------------------------------------------- #
# Sessions (display name -> FastF1 identifier)
# --------------------------------------------------------------------------- #
SESSION_TYPES: Dict[str, str] = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SS",
    "Sprint": "S",
    "Qualifying": "Q",
    "Race": "R",
}
DEFAULT_SESSION_TYPE: str = "Qualifying"
SESSION_NAME_COLUMNS: Tuple[str, ...] = (
    "Session1",
    "Session2",
    "Session3",
    "Session4",
    "Session5",
)

# --------------------------------------------------------------------------- #
# Lap data
# --------------------------------------------------------------------------- #
REQUIRED_LAP_COLUMNS: Tuple[str, ...] = ("Driver", "LapNumber", "LapTime")
TIME_TO_SECONDS_COLUMNS: Dict[str, str] = {
    "LapTime": "LapTimeSeconds",
    "Sector1Time": "Sector1Seconds",
    "Sector2Time": "Sector2Seconds",
    "Sector3Time": "Sector3Seconds",
}
SECTOR_KEYS: Tuple[str, ...] = ("S1", "S2", "S3")
SECTOR_SECONDS_COLUMNS: Dict[str, str] = {
    "S1": "Sector1Seconds",
    "S2": "Sector2Seconds",
    "S3": "Sector3Seconds",
}
QUICK_LAP_THRESHOLD: float = 1.07  # 107 % rule used for "quick laps only"
TIE_TOLERANCE_S: float = 0.0005  # differences at or below this are a tie

# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
DISTANCE_COLUMN: str = "Distance"
TELEMETRY_CHANNELS: Dict[str, Dict[str, Any]] = {
    "Speed": {"column": "Speed", "label": "Speed", "unit": "km/h", "step": False},
    "Throttle": {"column": "Throttle", "label": "Throttle", "unit": "%", "step": False},
    "Brake": {"column": "Brake", "label": "Brake (0 = off, 1 = on)", "unit": "on/off", "step": True},
    "RPM": {"column": "RPM", "label": "Engine speed", "unit": "rpm", "step": False},
    "Gear": {"column": "nGear", "label": "Gear", "unit": "gear", "step": True},
}
REQUIRED_TELEMETRY_CHANNELS: Tuple[str, ...] = ("Speed",)
DISTANCE_ALIGN_TOLERANCE_M: float = 25.0  # max gap when matching samples by distance
FULL_THROTTLE_THRESHOLD_PCT: float = 99.0

# --------------------------------------------------------------------------- #
# Plot styling
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Plot styling
# --------------------------------------------------------------------------- #
PLOT_STYLE: str = "whitegrid"
PLOT_CONTEXT: str = "paper"
FIGURE_DPI: int = 120

FIGSIZE_LAPS: Tuple[float, float] = (4.8, 2.25)
FIGSIZE_SECTORS: Tuple[float, float] = (4.2, 2.25)
FIGSIZE_TELEMETRY: Tuple[float, float] = (5.0, 1.95)
FIGSIZE_TRACK: Tuple[float, float] = (4.2, 3.7)

LINE_WIDTH: float = 1.5
MARKER_SIZE: float = 3.5
DRIVER_COLORS: Tuple[str, str] = ("#E10600", "#1E88E5")
TITLE_FONT_SIZE: int = 9
LABEL_FONT_SIZE: int = 7
TICK_FONT_SIZE: int = 6
LEGEND_FONT_SIZE: int = 6
ANNOTATION_FONT_SIZE: int = 6

# --------------------------------------------------------------------------- #
# Personalisation (edit these - they appear in the dashboard header/footer)
# --------------------------------------------------------------------------- #
BUILDER_NAME: str = "UNDERCUT DEPARTMENT"  # set to "" to hide the credit line
BUILDER_TAGLINE: str = "Subject to post-session investigation."
FAVOURITE_DRIVER: str = "PIA: Unbothered racecraft"  # e.g. "LEC": pre-selected as Driver 1 when present in a session
APP_TAGLINE: str = "It's a bit late now, isn't it?"

# --------------------------------------------------------------------------- #
# Pit-wall theme
# --------------------------------------------------------------------------- #
THEME_BACKGROUND: str = "#0B0B10"
THEME_PANEL: str = "#15151D"
THEME_PANEL_BORDER: str = "#2A2A36"
THEME_TEXT: str = "#F2F2F5"
THEME_MUTED: str = "#9A9AAB"
THEME_ACCENT: str = "#E10600"  # F1 red
FONT_DISPLAY: str = "Titillium Web"
FONT_MONO: str = "JetBrains Mono"
TEAM_COLOUR_MIN_LUMINANCE: float = 0.05  # colours darker than this are lightened for dark plots
TEAMMATE_LIGHTEN_FRACTION: float = 0.55  # second teammate is mixed this far towards white
SAME_COLOUR_DISTANCE: float = 0.12  # colours closer than this (0-1) count as "the same"

# Timing-screen colours (F1 broadcast convention)
TIMING_PURPLE: str = "#B138DD"  # fastest of everyone in the session
TIMING_GREEN: str = "#00D26A"  # driver's own personal best
TIMING_YELLOW: str = "#F5C518"  # slower than personal best

# Tyre compounds (broadcast colours)
TYRE_COLOURS: Dict[str, str] = {
    "SOFT": "#E10600",
    "MEDIUM": "#FFD12E",
    "HARD": "#F2F2F2",
    "INTERMEDIATE": "#43B02A",
    "WET": "#0067AD",
}
TYRE_LETTERS: Dict[str, str] = {
    "SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W",
}
UNKNOWN_TYRE_COLOUR: str = "#6B6B7B"
MIN_STINT_LAPS_FOR_TREND: int = 4

# Corner detection (corners are found as speed minima; they are NOT official turn numbers)
CORNER_MIN_SPEED_DROP_KMH: float = 35.0  # speed lost from the previous peak to count as a corner
CORNER_MIN_SEPARATION_M: float = 120.0
CORNER_BRAKE_SEARCH_M: float = 400.0  # how far before an apex to look for the brake point
CORNER_THROTTLE_SEARCH_M: float = 400.0  # how far after an apex to look for full throttle
CORNER_MATCH_WINDOW_M: float = 90.0  # other driver's apex must be this close to count as the same corner

# Track dominance map
DOMINANCE_SEGMENTS: int = 25
FIGSIZE_TRACK: Tuple[float, float] = (7.5, 6.5)
POSITION_MATCH_TOLERANCE_S: float = 0.5  # max time gap when joining position samples to car data
