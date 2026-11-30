"""Sector (S1/S2/S3) comparison between two drivers.

Inputs are the valid-lap DataFrames produced by
:func:`src.lap_analysis.get_valid_laps`, which already contain
``Sector1Seconds``, ``Sector2Seconds`` and ``Sector3Seconds``.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config
from src.lap_analysis import faster_label, format_delta, format_lap_time


class NoSectorDataError(ValueError):
    """Raised when neither driver has any sector times to compare."""


def has_sector_data(valid_laps: pd.DataFrame) -> bool:
    """Return True if at least one sector time is present in ``valid_laps``."""
    columns = list(config.SECTOR_SECONDS_COLUMNS.values())
    present = [c for c in columns if c in valid_laps.columns]
    return bool(present) and bool(valid_laps[present].notna().any().any())


def compare_sectors_by_lap(
    valid_a: pd.DataFrame,
    valid_b: pd.DataFrame,
    driver_a: str,
    driver_b: str,
) -> pd.DataFrame:
    """Compare S1/S2/S3 per lap for the lap numbers both drivers completed validly.

    Returns:
        One row per common lap with, for each sector ``S``: ``S_A`` and ``S_B``
        (seconds), ``S_Delta`` (``A - B``; negative means driver A was quicker)
        and ``S_Faster`` (driver code, ``"Tie"`` or ``"N/A"`` if a time is missing).
    """
    rename_a: Dict[str, str] = {}
    rename_b: Dict[str, str] = {}
    for sector, column in config.SECTOR_SECONDS_COLUMNS.items():
        rename_a[column] = f"{sector}_A"
        rename_b[column] = f"{sector}_B"

    keep = ["LapNumber"] + list(config.SECTOR_SECONDS_COLUMNS.values())
    a = valid_a[keep].rename(columns=rename_a)
    b = valid_b[keep].rename(columns=rename_b)
    merged = a.merge(b, on="LapNumber", how="inner").sort_values("LapNumber")
    merged["LapNumber"] = merged["LapNumber"].astype(int)

    ordered: List[str] = ["LapNumber"]
    for sector in config.SECTOR_KEYS:
        delta = merged[f"{sector}_A"] - merged[f"{sector}_B"]
        merged[f"{sector}_Delta"] = delta
        merged[f"{sector}_Faster"] = [
            faster_label(d, driver_a, driver_b) for d in delta
        ]
        ordered += [f"{sector}_A", f"{sector}_B", f"{sector}_Delta", f"{sector}_Faster"]
    return merged[ordered].reset_index(drop=True)


def overall_sector_summary(
    valid_a: pd.DataFrame,
    valid_b: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    per_lap: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Summarise sector performance across the whole session.

    Best and average sector times use *all* of each driver's valid laps. The
    per-lap win counts use only laps both drivers completed.

    Returns:
        One row per sector with ``Best_A/B/Delta/Advantage``,
        ``Avg_A/B/Delta/Advantage`` and ``LapsFaster_A``, ``LapsFaster_B``,
        ``LapsTied``.

    Raises:
        NoSectorDataError: If neither driver has any sector time.
    """
    if not (has_sector_data(valid_a) or has_sector_data(valid_b)):
        raise NoSectorDataError(
            "No sector times are available for either driver in this session."
        )
    if per_lap is None:
        per_lap = compare_sectors_by_lap(valid_a, valid_b, driver_a, driver_b)

    rows = []
    for sector, column in config.SECTOR_SECONDS_COLUMNS.items():
        best_a, best_b = valid_a[column].min(), valid_b[column].min()
        avg_a, avg_b = valid_a[column].mean(), valid_b[column].mean()
        best_delta, avg_delta = best_a - best_b, avg_a - avg_b
        faster = per_lap[f"{sector}_Faster"]
        rows.append(
            {
                "Sector": sector,
                "Best_A": best_a,
                "Best_B": best_b,
                "Best_Delta": best_delta,
                "Best_Advantage": faster_label(best_delta, driver_a, driver_b),
                "Avg_A": avg_a,
                "Avg_B": avg_b,
                "Avg_Delta": avg_delta,
                "Avg_Advantage": faster_label(avg_delta, driver_a, driver_b),
                "LapsFaster_A": int((faster == driver_a).sum()),
                "LapsFaster_B": int((faster == driver_b).sum()),
                "LapsTied": int((faster == "Tie").sum()),
            }
        )
    return pd.DataFrame(rows)


def theoretical_best_lap(valid_laps: pd.DataFrame) -> float:
    """Sum of a driver's best S1, S2 and S3 (seconds); NaN if any sector is missing."""
    bests = [valid_laps[c].min() for c in config.SECTOR_SECONDS_COLUMNS.values()]
    if any(pd.isna(v) for v in bests):
        return float("nan")
    return float(sum(bests))


def overall_advantage(
    summary: pd.DataFrame, driver_a: str, driver_b: str, metric: str = "Best"
) -> Dict[str, int]:
    """Count the sectors each driver leads on ``metric`` (``"Best"`` or ``"Avg"``)."""
    column = f"{metric}_Advantage"
    if column not in summary.columns:
        raise ValueError(f"Unknown sector metric '{metric}'. Use 'Best' or 'Avg'.")
    return {
        driver_a: int((summary[column] == driver_a).sum()),
        driver_b: int((summary[column] == driver_b).sum()),
        "Tie": int((summary[column] == "Tie").sum()),
    }


def summarise_sector_comparison(
    summary: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    theoretical_a: float = float("nan"),
    theoretical_b: float = float("nan"),
) -> List[str]:
    """Produce plain-language findings about sector performance."""
    lines: List[str] = []
    for _, row in summary.iterrows():
        advantage = row["Best_Advantage"]
        if advantage == "N/A":
            lines.append(f"{row['Sector']}: not enough data to compare best sector times.")
        elif advantage == "Tie":
            lines.append(f"{row['Sector']}: both drivers set the same best time.")
        else:
            lines.append(
                f"{row['Sector']}: {advantage} holds the best sector time, "
                f"by {abs(row['Best_Delta']):.3f} s "
                f"(average gap {format_delta(row['Avg_Delta'])} for {driver_a} vs {driver_b})."
            )

    counts = overall_advantage(summary, driver_a, driver_b, "Best")
    if counts[driver_a] != counts[driver_b]:
        leader = driver_a if counts[driver_a] > counts[driver_b] else driver_b
        lines.append(
            f"Overall: {leader} has the best time in "
            f"{max(counts[driver_a], counts[driver_b])} of {len(summary)} sectors."
        )
    else:
        lines.append(
            f"Overall: the best sector times are split evenly "
            f"({counts[driver_a]} each, {counts['Tie']} tied)."
        )

    if not (np.isnan(theoretical_a) or np.isnan(theoretical_b)):
        gap = theoretical_a - theoretical_b
        if abs(gap) <= config.TIE_TOLERANCE_S:
            lines.append(
                f"Theoretical best lap (sum of best sectors) is level at "
                f"{format_lap_time(theoretical_a)}."
            )
        else:
            leader = driver_a if gap < 0 else driver_b
            lines.append(
                f"Theoretical best lap (sum of best sectors): {leader} is quicker by "
                f"{abs(gap):.3f} s ({format_lap_time(theoretical_a)} for {driver_a} vs "
                f"{format_lap_time(theoretical_b)} for {driver_b})."
            )
    return lines


def session_best_sectors(
    laps: pd.DataFrame,
    *,
    exclude_pit_laps: bool = True,
    accurate_only: bool = False,
) -> Dict[str, float]:
    """Fastest S1/S2/S3 set by *any* driver on valid laps (the "purple" sector times).

    Returns:
        ``{"S1": seconds, "S2": ..., "S3": ...}``; NaN where no sector time exists.
    """
    from src.lap_analysis import get_valid_laps  # local import keeps module load order simple

    best = {key: float("nan") for key in config.SECTOR_KEYS}
    for driver in laps["Driver"].dropna().unique():
        valid = get_valid_laps(
            laps, str(driver), exclude_pit_laps=exclude_pit_laps, accurate_only=accurate_only
        )
        for key, column in config.SECTOR_SECONDS_COLUMNS.items():
            value = valid[column].min() if column in valid.columns else float("nan")
            if pd.notna(value) and (np.isnan(best[key]) or value < best[key]):
                best[key] = float(value)
    return best


def sector_timing_cells(
    valid_laps: pd.DataFrame, session_best: Dict[str, float]
) -> List[Dict[str, object]]:
    """Colour the sectors of a driver's fastest valid lap like the F1 timing screen.

    Status is ``"purple"`` (equals the session-best sector), ``"green"`` (the
    driver's own best sector) or ``"yellow"`` (slower than their best).

    Returns:
        One dict per sector (``sector``, ``seconds``, ``status``, ``personal_best``,
        ``session_best``); empty if the driver has no timed lap.
    """
    if valid_laps.empty:
        return []
    fastest = valid_laps.loc[valid_laps["LapTimeSeconds"].idxmin()]
    cells: List[Dict[str, object]] = []
    for key, column in config.SECTOR_SECONDS_COLUMNS.items():
        seconds = fastest.get(column, float("nan"))
        personal = valid_laps[column].min() if column in valid_laps.columns else float("nan")
        if pd.isna(seconds):
            status = "none"
        elif abs(seconds - session_best.get(key, float("nan"))) <= config.TIE_TOLERANCE_S:
            status = "purple"
        elif abs(seconds - personal) <= config.TIE_TOLERANCE_S:
            status = "green"
        else:
            status = "yellow"
        cells.append(
            {
                "sector": key,
                "seconds": None if pd.isna(seconds) else float(seconds),
                "status": status,
                "personal_best": None if pd.isna(personal) else float(personal),
                "session_best": session_best.get(key, float("nan")),
            }
        )
    return cells
