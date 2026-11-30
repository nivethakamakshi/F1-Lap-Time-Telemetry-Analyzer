"""Lap time extraction, descriptive statistics and driver-to-driver comparison.

All functions operate on pandas DataFrames in the FastF1 ``Laps`` layout, so they
can be unit-tested offline with synthetic data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

import config

_MS_PER_SECOND = 1000
_SECONDS_PER_MINUTE = 60


class NoValidLapsError(ValueError):
    """Raised when a driver has no laps that survive the validity filters."""


def format_lap_time(seconds: Optional[float]) -> str:
    """Format seconds as ``M:SS.mmm`` (for example ``83.456`` -> ``"1:23.456"``)."""
    if seconds is None or pd.isna(seconds):
        return "N/A"
    total_ms = int(round(float(seconds) * _MS_PER_SECOND))
    minutes, millis = divmod(total_ms, _SECONDS_PER_MINUTE * _MS_PER_SECOND)
    return f"{minutes}:{millis / _MS_PER_SECOND:06.3f}"


def format_delta(seconds: Optional[float]) -> str:
    """Format a time difference with an explicit sign, e.g. ``"+0.123 s"``."""
    if seconds is None or pd.isna(seconds):
        return "N/A"
    return f"{float(seconds):+.3f} s"


def faster_label(
    delta: Optional[float],
    driver_a: str,
    driver_b: str,
    tolerance: float = config.TIE_TOLERANCE_S,
) -> str:
    """Name the quicker driver for ``delta = time_a - time_b``.

    Returns ``"N/A"`` for missing data and ``"Tie"`` when the gap is within
    ``tolerance`` seconds.
    """
    if delta is None or pd.isna(delta):
        return "N/A"
    if abs(float(delta)) <= tolerance:
        return "Tie"
    return driver_a if float(delta) < 0 else driver_b


def add_seconds_columns(laps: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``laps`` with lap and sector times also expressed in seconds.

    Columns added (see ``config.TIME_TO_SECONDS_COLUMNS``): ``LapTimeSeconds``,
    ``Sector1Seconds``, ``Sector2Seconds`` and ``Sector3Seconds``. Missing
    source columns produce all-NaN seconds columns; no values are invented.
    """
    out = laps.copy()
    for source, target in config.TIME_TO_SECONDS_COLUMNS.items():
        if source in out.columns:
            out[target] = pd.to_timedelta(out[source]).dt.total_seconds()
        else:
            out[target] = np.nan
    return out


def get_valid_laps(
    laps: pd.DataFrame,
    driver: str,
    *,
    exclude_pit_laps: bool = True,
    accurate_only: bool = False,
    quick_laps_only: bool = False,
) -> pd.DataFrame:
    """Extract one driver's valid timed laps.

    A lap is excluded when it has no lap time, is flagged as deleted (for
    example track limits), or - depending on the options - is an in/out lap,
    is not flagged accurate, or is slower than the quick-lap threshold.

    Args:
        laps: Session laps (``session.laps`` or a compatible DataFrame).
        driver: Driver abbreviation, e.g. ``"VER"``.
        exclude_pit_laps: Drop laps with a pit-in or pit-out timestamp.
        accurate_only: Keep only laps FastF1 flags as ``IsAccurate``.
        quick_laps_only: Keep only laps within ``config.QUICK_LAP_THRESHOLD`` of
            the driver's fastest valid lap.

    Returns:
        Valid laps sorted by lap number, including ``*Seconds`` columns. May be
        empty if nothing survives the filters.

    Raises:
        ValueError: If required columns are missing from ``laps``.
    """
    missing = [c for c in config.REQUIRED_LAP_COLUMNS if c not in laps.columns]
    if missing:
        raise ValueError(
            f"Lap data is missing required column(s): {', '.join(missing)}."
        )

    driver_laps = laps[laps["Driver"] == driver]
    mask = driver_laps["LapTime"].notna()
    if "Deleted" in driver_laps.columns:
        mask &= ~driver_laps["Deleted"].eq(True)
    if exclude_pit_laps:
        for column in ("PitInTime", "PitOutTime"):
            if column in driver_laps.columns:
                mask &= driver_laps[column].isna()
    if accurate_only and "IsAccurate" in driver_laps.columns:
        mask &= driver_laps["IsAccurate"].eq(True)

    valid = add_seconds_columns(driver_laps[mask])
    if quick_laps_only and not valid.empty:
        limit = valid["LapTimeSeconds"].min() * config.QUICK_LAP_THRESHOLD
        valid = valid[valid["LapTimeSeconds"] <= limit]
    return valid.sort_values("LapNumber").reset_index(drop=True)


def lap_progression(valid_laps: pd.DataFrame) -> pd.DataFrame:
    """Return lap number, lap time (s) and tyre information ready for plotting."""
    columns = ["LapNumber", "LapTimeSeconds"]
    columns += [c for c in ("Compound", "Stint", "TyreLife") if c in valid_laps.columns]
    out = valid_laps[columns].copy()
    out["LapNumber"] = out["LapNumber"].astype(int)
    return out.reset_index(drop=True)


@dataclass(frozen=True)
class LapStats:
    """Descriptive lap-time statistics for one driver (all times in seconds)."""

    driver: str
    lap_count: int
    fastest_s: float
    fastest_lap_number: int
    average_s: float
    median_s: float
    slowest_s: float
    slowest_lap_number: int
    std_s: float


def compute_lap_stats(valid_laps: pd.DataFrame, driver: str) -> LapStats:
    """Compute fastest, average, median, slowest and spread of valid laps.

    Raises:
        NoValidLapsError: If ``valid_laps`` is empty.
    """
    if valid_laps.empty:
        raise NoValidLapsError(
            f"{driver} has no valid timed laps with the current filters. "
            "Try including in/out laps or disabling 'accurate laps only'."
        )
    times = valid_laps["LapTimeSeconds"]
    fastest_row = valid_laps.loc[times.idxmin()]
    slowest_row = valid_laps.loc[times.idxmax()]
    return LapStats(
        driver=driver,
        lap_count=int(len(valid_laps)),
        fastest_s=float(times.min()),
        fastest_lap_number=int(fastest_row["LapNumber"]),
        average_s=float(times.mean()),
        median_s=float(times.median()),
        slowest_s=float(times.max()),
        slowest_lap_number=int(slowest_row["LapNumber"]),
        std_s=float(times.std()) if len(times) > 1 else float("nan"),
    )


def lap_stats_table(stats: Sequence[LapStats], *, formatted: bool = False) -> pd.DataFrame:
    """Tabulate :class:`LapStats` objects, one row per driver.

    Args:
        stats: Statistics to tabulate.
        formatted: If True, times are ``M:SS.mmm`` strings suitable for display;
            otherwise numeric seconds are returned.
    """
    rows = []
    for s in stats:
        if formatted:
            rows.append(
                {
                    "Driver": s.driver,
                    "Laps": s.lap_count,
                    "Fastest": format_lap_time(s.fastest_s),
                    "Fastest lap #": s.fastest_lap_number,
                    "Average": format_lap_time(s.average_s),
                    "Median": format_lap_time(s.median_s),
                    "Slowest": format_lap_time(s.slowest_s),
                    "Std dev (s)": round(s.std_s, 3) if not np.isnan(s.std_s) else np.nan,
                }
            )
        else:
            rows.append(
                {
                    "Driver": s.driver,
                    "Laps": s.lap_count,
                    "Fastest_s": s.fastest_s,
                    "FastestLap": s.fastest_lap_number,
                    "Average_s": s.average_s,
                    "Median_s": s.median_s,
                    "Slowest_s": s.slowest_s,
                    "StdDev_s": s.std_s,
                }
            )
    return pd.DataFrame(rows)


def compute_lap_deltas(
    valid_a: pd.DataFrame,
    valid_b: pd.DataFrame,
    driver_a: str,
    driver_b: str,
) -> pd.DataFrame:
    """Compare two drivers lap by lap on the lap numbers both completed validly.

    Returns:
        DataFrame with ``LapNumber``, ``LapTimeA``, ``LapTimeB`` (seconds),
        ``Delta`` (``A - B``; negative means driver A was quicker) and ``Faster``
        (driver code, ``"Tie"`` or ``"N/A"``). Empty if no lap numbers overlap.
    """
    a = valid_a[["LapNumber", "LapTimeSeconds"]].rename(
        columns={"LapTimeSeconds": "LapTimeA"}
    )
    b = valid_b[["LapNumber", "LapTimeSeconds"]].rename(
        columns={"LapTimeSeconds": "LapTimeB"}
    )
    merged = a.merge(b, on="LapNumber", how="inner").sort_values("LapNumber")
    merged["LapNumber"] = merged["LapNumber"].astype(int)
    merged["Delta"] = merged["LapTimeA"] - merged["LapTimeB"]
    merged["Faster"] = [faster_label(d, driver_a, driver_b) for d in merged["Delta"]]
    return merged.reset_index(drop=True)


def _gap_sentence(metric: str, a: str, b: str, value_a: float, value_b: float) -> str:
    """Describe which driver is quicker on a lap-time metric."""
    gap = value_a - value_b
    if abs(gap) <= config.TIE_TOLERANCE_S:
        return (
            f"{metric}: {a} and {b} are level at {format_lap_time(value_a)}."
        )
    leader, trailer = (a, b) if gap < 0 else (b, a)
    leader_value, trailer_value = (value_a, value_b) if gap < 0 else (value_b, value_a)
    return (
        f"{metric}: {leader} is quicker by {abs(gap):.3f} s "
        f"({format_lap_time(leader_value)} vs {format_lap_time(trailer_value)} for {trailer})."
    )


def summarise_lap_comparison(
    stats_a: LapStats,
    stats_b: LapStats,
    deltas: pd.DataFrame,
) -> List[str]:
    """Produce plain-language findings comparing two drivers' lap times."""
    a, b = stats_a.driver, stats_b.driver
    lines = [
        _gap_sentence("Fastest lap", a, b, stats_a.fastest_s, stats_b.fastest_s),
        _gap_sentence("Average lap", a, b, stats_a.average_s, stats_b.average_s),
    ]

    if deltas.empty:
        lines.append(
            f"No lap numbers were validly timed by both {a} and {b}, so a "
            "lap-by-lap comparison is not possible."
        )
    else:
        wins_a = int((deltas["Faster"] == a).sum())
        wins_b = int((deltas["Faster"] == b).sum())
        ties = int((deltas["Faster"] == "Tie").sum())
        mean_delta = float(deltas["Delta"].mean())
        lines.append(
            f"Over {len(deltas)} comparable laps, {a} was faster on {wins_a}, "
            f"{b} on {wins_b} and {ties} were ties; the mean difference "
            f"({a} - {b}) is {format_delta(mean_delta)}."
        )

    if not (np.isnan(stats_a.std_s) or np.isnan(stats_b.std_s)):
        steadier = a if stats_a.std_s < stats_b.std_s else b
        if np.isclose(stats_a.std_s, stats_b.std_s, atol=config.TIE_TOLERANCE_S):
            lines.append("Consistency: both drivers show the same lap-time spread.")
        else:
            lines.append(
                f"Consistency: {steadier} was steadier "
                f"(std dev {min(stats_a.std_s, stats_b.std_s):.3f} s vs "
                f"{max(stats_a.std_s, stats_b.std_s):.3f} s)."
            )
    return lines


def stint_summary(valid_laps: pd.DataFrame) -> pd.DataFrame:
    """Summarise each tyre stint of one driver's valid laps.

    Returns:
        One row per stint with ``Stint``, ``Compound``, ``Laps``, ``FirstLap``,
        ``LastLap``, ``Best_s``, ``Avg_s`` and ``TrendSPerLap`` - the slope of a
        straight-line fit of lap time against lap number (positive = getting
        slower). The trend mixes tyre wear with fuel burn and traffic, and is
        NaN for stints shorter than ``config.MIN_STINT_LAPS_FOR_TREND`` laps.
        Empty if the laps carry no compound information.
    """
    columns = ["Stint", "Compound", "Laps", "FirstLap", "LastLap", "Best_s", "Avg_s", "TrendSPerLap"]
    if valid_laps.empty or "Compound" not in valid_laps.columns:
        return pd.DataFrame(columns=columns)

    data = valid_laps.copy()
    data["Compound"] = data["Compound"].fillna("UNKNOWN").astype(str).str.upper()
    data["_stint"] = data["Stint"] if "Stint" in data.columns else 1.0
    rows = []
    for (stint, compound), group in data.groupby(["_stint", "Compound"], dropna=False, sort=False):
        group = group.sort_values("LapNumber")
        laps = group["LapNumber"].astype(int)
        times = group["LapTimeSeconds"]
        trend = float("nan")
        if len(group) >= config.MIN_STINT_LAPS_FOR_TREND and laps.nunique() > 1:
            trend = float(np.polyfit(laps.to_numpy(dtype=float), times.to_numpy(dtype=float), 1)[0])
        rows.append(
            {
                "Stint": int(stint) if pd.notna(stint) else 0,
                "Compound": compound,
                "Laps": int(len(group)),
                "FirstLap": int(laps.min()),
                "LastLap": int(laps.max()),
                "Best_s": float(times.min()),
                "Avg_s": float(times.mean()),
                "TrendSPerLap": trend,
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("FirstLap").reset_index(drop=True)
