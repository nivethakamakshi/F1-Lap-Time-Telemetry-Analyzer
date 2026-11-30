"""Team colours and colour maths for the pit-wall look.

Plots and cards use each driver's real team colour when the data source supplies
one (OpenF1 ``team_colour``, FastF1 ``TeamColor``). Two problems are handled so the
comparison always stays readable on a dark background:

* **Teammates** share a colour, so the second driver gets a lightened tint.
* **Very dark** team colours are lightened until they are visible.

When no team colour is available the neutral ``config.DRIVER_COLORS`` are used.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

import pandas as pd
from matplotlib.colors import to_hex, to_rgb

import config

_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")


def normalise_hex(value: Any) -> Optional[str]:
    """Return ``"#RRGGBB"`` for a 6-digit hex string (with or without ``#``), else None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    match = _HEX.match(str(value).strip())
    return f"#{match.group(1).upper()}" if match else None


def relative_luminance(colour: str) -> float:
    """WCAG relative luminance (0 = black, 1 = white)."""
    channels = []
    for c in to_rgb(colour):
        channels.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def lighten(colour: str, fraction: float) -> str:
    """Mix ``colour`` towards white by ``fraction`` (0 = unchanged, 1 = white)."""
    r, g, b = to_rgb(colour)
    return to_hex((r + (1 - r) * fraction, g + (1 - g) * fraction, b + (1 - b) * fraction)).upper()


def colour_distance(first: str, second: str) -> float:
    """Euclidean RGB distance scaled to 0-1."""
    a, b = to_rgb(first), to_rgb(second)
    return float((sum((x - y) ** 2 for x, y in zip(a, b)) / 3) ** 0.5)


def ensure_visible(colour: str) -> str:
    """Lighten ``colour`` until it is bright enough for the dark theme."""
    for _ in range(5):
        if relative_luminance(colour) >= config.TEAM_COLOUR_MIN_LUMINANCE:
            break
        colour = lighten(colour, 0.25)
    return colour


def _team_info(session: Any, driver: str) -> Tuple[Optional[str], str]:
    """Return ``(team colour, team name)`` for a driver, from ``session.results``."""
    try:
        results = session.results
        row = results[results["Abbreviation"] == driver].iloc[0]
    except Exception:
        return None, ""
    colour = None
    for column in ("TeamColour", "TeamColor"):
        if column in row.index:
            colour = normalise_hex(row[column])
            if colour:
                break
    team = str(row["TeamName"]) if "TeamName" in row.index and pd.notna(row["TeamName"]) else ""
    return colour, team


def team_name(session: Any, driver: str) -> str:
    """The driver's team name, or an empty string if unknown."""
    return _team_info(session, driver)[1]


def resolve_driver_colors(session: Any, driver_a: str, driver_b: str) -> Tuple[str, str]:
    """Pick two clearly different plot colours for a driver pair.

    Uses team colours when known. Teammates, or two colours that are too alike,
    get a lightened second colour; if that is still too similar, the neutral
    default for that slot is used.
    """
    defaults = config.DRIVER_COLORS
    colour_a, team_a = _team_info(session, driver_a)
    colour_b, team_b = _team_info(session, driver_b)
    first = ensure_visible(colour_a) if colour_a else defaults[0]
    second = ensure_visible(colour_b) if colour_b else defaults[1]

    same_team = bool(team_a) and team_a == team_b
    if same_team or colour_distance(first, second) < config.SAME_COLOUR_DISTANCE:
        second = lighten(first, config.TEAMMATE_LIGHTEN_FRACTION)
        if colour_distance(first, second) < config.SAME_COLOUR_DISTANCE:
            second = defaults[1] if colour_distance(first, defaults[1]) >= config.SAME_COLOUR_DISTANCE else defaults[0]
    return first, second
