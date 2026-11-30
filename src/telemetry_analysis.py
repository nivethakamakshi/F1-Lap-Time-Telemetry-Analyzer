"""Telemetry retrieval, distance alignment and channel summaries.

Design rules:
    * Telemetry is read from FastF1 *car data* (the raw ~4 Hz sensor stream) with
      FastF1's cumulative ``Distance`` channel added. Position data is not merged
      in, because merging resamples channels.
    * Missing values are never interpolated or fabricated. Aligning two laps by
      distance matches each sample of driver A to the *nearest existing* sample of
      driver B within a tolerance; samples with no close match are dropped.
    * Sessions without telemetry raise :class:`TelemetryUnavailableError`, which
      callers can catch to show a graceful fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import config
from src.lap_analysis import NoValidLapsError, format_lap_time, get_valid_laps


POSITION_COLUMNS = ("X", "Y")  # optional track-position channels (OpenF1 / demo)


class TelemetryUnavailableError(RuntimeError):
    """Raised when telemetry for a lap is missing, empty or unusable."""


@dataclass(frozen=True)
class TelemetryComparison:
    """Telemetry for one lap of each driver plus their distance-aligned overlay."""

    driver_a: str
    driver_b: str
    lap_number_a: int
    lap_number_b: int
    lap_time_a_s: float
    lap_time_b_s: float
    telemetry_a: pd.DataFrame
    telemetry_b: pd.DataFrame
    aligned: pd.DataFrame
    stats_a: Dict[str, float]
    stats_b: Dict[str, float]


def select_driver_lap(
    laps: pd.DataFrame,
    driver: str,
    lap_number: Optional[int] = None,
    *,
    exclude_pit_laps: bool = True,
    accurate_only: bool = False,
) -> Any:
    """Pick one valid lap of a driver: the fastest, or a specific lap number.

    Returns:
        The lap row (a FastF1 ``Lap`` when ``laps`` is ``session.laps``).

    Raises:
        NoValidLapsError: If the driver has no valid lap, or not the requested one.
    """
    valid = get_valid_laps(
        laps,
        driver,
        exclude_pit_laps=exclude_pit_laps,
        accurate_only=accurate_only,
    )
    if valid.empty:
        raise NoValidLapsError(
            f"{driver} has no valid laps to take telemetry from with the current filters."
        )
    if lap_number is None:
        return valid.loc[valid["LapTimeSeconds"].idxmin()]
    match = valid[valid["LapNumber"] == lap_number]
    if match.empty:
        raise NoValidLapsError(
            f"{driver} has no valid lap number {lap_number}. "
            f"Valid laps: {', '.join(str(int(n)) for n in valid['LapNumber'])}."
        )
    return match.iloc[0]


def validate_telemetry(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Check raw telemetry and reduce it to the distance and configured channels.

    Raises:
        TelemetryUnavailableError: If the data is empty or lacks distance or the
            required channels.
    """
    if telemetry is None or len(telemetry) == 0:
        raise TelemetryUnavailableError(
            "The telemetry for this lap is empty. Telemetry is not published "
            "for every session; try a different session or lap."
        )
    needed = [config.DISTANCE_COLUMN] + [
        config.TELEMETRY_CHANNELS[key]["column"]
        for key in config.REQUIRED_TELEMETRY_CHANNELS
    ]
    missing = [c for c in needed if c not in telemetry.columns]
    if missing:
        raise TelemetryUnavailableError(
            f"Telemetry is missing required channel(s): {', '.join(missing)}."
        )

    columns = (
        [config.DISTANCE_COLUMN]
        + [
            spec["column"]
            for spec in config.TELEMETRY_CHANNELS.values()
            if spec["column"] in telemetry.columns
        ]
        + [c for c in POSITION_COLUMNS if c in telemetry.columns]
    )
    out = pd.DataFrame(telemetry[columns]).copy()
    for column in columns:
        out[column] = out[column].astype("float64")  # bool Brake -> 0.0 / 1.0
    out = out.dropna(subset=[config.DISTANCE_COLUMN])
    if out.empty:
        raise TelemetryUnavailableError(
            "Telemetry contains no samples with a valid distance."
        )
    return out.sort_values(config.DISTANCE_COLUMN).reset_index(drop=True)


def missing_channels(telemetry: pd.DataFrame) -> List[str]:
    """Names of configured channels that are absent or entirely empty in ``telemetry``."""
    absent = []
    for key, spec in config.TELEMETRY_CHANNELS.items():
        column = spec["column"]
        if column not in telemetry.columns or telemetry[column].isna().all():
            absent.append(key)
    return absent


def get_lap_telemetry(lap: Any) -> pd.DataFrame:
    """Retrieve validated car telemetry (with distance) for a single lap.

    Args:
        lap: A FastF1 ``Lap`` (or any object with ``get_car_data()``).

    Raises:
        TelemetryUnavailableError: If telemetry cannot be retrieved or is unusable.
    """
    try:
        car_data = lap.get_car_data().add_distance()
    except Exception as exc:
        raise TelemetryUnavailableError(
            f"Telemetry could not be retrieved for this lap ({exc}). "
            "Try another lap or session; telemetry is not published for every session."
        ) from exc
    return validate_telemetry(pd.DataFrame(car_data))


def align_by_distance(
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    tolerance_m: float = config.DISTANCE_ALIGN_TOLERANCE_M,
) -> pd.DataFrame:
    """Match each sample of driver A to the nearest sample of driver B by distance.

    No values are interpolated: every output value is an original sensor
    reading. Rows with no driver-B sample within ``tolerance_m`` are dropped.

    Returns:
        DataFrame with ``Distance`` (driver A's distance), ``Distance_B``,
        ``MatchGap_m``, ``<channel>_A`` / ``<channel>_B`` for channels present in
        both laps, and ``Speed_Delta`` (A - B, km/h) when speed is available.
    """
    distance = config.DISTANCE_COLUMN
    channels = [
        spec["column"]
        for spec in config.TELEMETRY_CHANNELS.values()
        if spec["column"] in telemetry_a.columns and spec["column"] in telemetry_b.columns
    ]

    position = [c for c in POSITION_COLUMNS if c in telemetry_a.columns]
    left = telemetry_a[[distance] + channels + position].rename(
        columns={c: f"{c}_A" for c in channels}
    )
    right = telemetry_b[[distance] + channels].rename(
        columns={distance: "Distance_B", **{c: f"{c}_B" for c in channels}}
    )
    left = left.sort_values(distance)
    right = right.sort_values("Distance_B")

    merged = pd.merge_asof(
        left,
        right,
        left_on=distance,
        right_on="Distance_B",
        direction="nearest",
        tolerance=tolerance_m,
    ).dropna(subset=["Distance_B"])

    merged["MatchGap_m"] = (merged[distance] - merged["Distance_B"]).abs()
    speed = config.TELEMETRY_CHANNELS["Speed"]["column"]
    if f"{speed}_A" in merged.columns:
        merged["Speed_Delta"] = merged[f"{speed}_A"] - merged[f"{speed}_B"]
    return merged.reset_index(drop=True)


def telemetry_summary_stats(telemetry: pd.DataFrame) -> Dict[str, float]:
    """Summarise a lap's telemetry. Metrics for absent channels are NaN.

    Percentages are shares of telemetry *samples* (the stream is time-sampled),
    so they approximate the share of lap time.
    """

    def series(column_key: str) -> pd.Series:
        column = config.TELEMETRY_CHANNELS[column_key]["column"]
        if column in telemetry.columns:
            return telemetry[column].dropna()
        return pd.Series(dtype="float64")

    speed, throttle = series("Speed"), series("Throttle")
    brake, rpm, gear = series("Brake"), series("RPM"), series("Gear")
    nan = float("nan")
    return {
        "top_speed_kmh": float(speed.max()) if len(speed) else nan,
        "min_speed_kmh": float(speed.min()) if len(speed) else nan,
        "avg_speed_kmh": float(speed.mean()) if len(speed) else nan,
        "full_throttle_pct": float(
            (throttle >= config.FULL_THROTTLE_THRESHOLD_PCT).mean() * 100
        )
        if len(throttle)
        else nan,
        "braking_pct": float((brake > 0).mean() * 100) if len(brake) else nan,
        "max_rpm": float(rpm.max()) if len(rpm) else nan,
        "gear_changes": float((gear.diff().dropna() != 0).sum()) if len(gear) > 1 else nan,
    }


def build_telemetry_comparison(
    laps: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    lap_number: Optional[int] = None,
    *,
    exclude_pit_laps: bool = True,
    accurate_only: bool = False,
) -> TelemetryComparison:
    """Select one lap per driver, fetch their telemetry and align it by distance.

    Args:
        laps: Session laps.
        driver_a: First driver abbreviation.
        driver_b: Second driver abbreviation.
        lap_number: Use this lap for both drivers; ``None`` uses each driver's
            fastest valid lap.

    Raises:
        TelemetryUnavailableError: If telemetry is unavailable for either driver.
        NoValidLapsError: If a driver has no suitable lap.
    """
    selections = {}
    for driver in (driver_a, driver_b):
        lap = select_driver_lap(
            laps,
            driver,
            lap_number,
            exclude_pit_laps=exclude_pit_laps,
            accurate_only=accurate_only,
        )
        try:
            telemetry = get_lap_telemetry(lap)
        except TelemetryUnavailableError as exc:
            raise TelemetryUnavailableError(f"{driver}: {exc}") from exc
        selections[driver] = (lap, telemetry)

    lap_a, tel_a = selections[driver_a]
    lap_b, tel_b = selections[driver_b]
    return TelemetryComparison(
        driver_a=driver_a,
        driver_b=driver_b,
        lap_number_a=int(lap_a["LapNumber"]),
        lap_number_b=int(lap_b["LapNumber"]),
        lap_time_a_s=float(lap_a["LapTimeSeconds"]),
        lap_time_b_s=float(lap_b["LapTimeSeconds"]),
        telemetry_a=tel_a,
        telemetry_b=tel_b,
        aligned=align_by_distance(tel_a, tel_b),
        stats_a=telemetry_summary_stats(tel_a),
        stats_b=telemetry_summary_stats(tel_b),
    )


def _compare_metric(
    label: str,
    unit: str,
    a: str,
    b: str,
    value_a: float,
    value_b: float,
    higher_is: str,
    decimals: int = 1,
) -> Optional[str]:
    """Sentence comparing one telemetry metric, or None if either value is missing."""
    if np.isnan(value_a) or np.isnan(value_b):
        return None
    if round(value_a, decimals) == round(value_b, decimals):
        return f"{label}: identical for both drivers ({value_a:.{decimals}f} {unit})."
    leader = a if value_a > value_b else b
    return (
        f"{label}: {leader} has the higher value ({higher_is}) - "
        f"{a} {value_a:.{decimals}f} {unit} vs {b} {value_b:.{decimals}f} {unit}."
    )


def summarise_telemetry_comparison(comparison: TelemetryComparison) -> List[str]:
    """Produce plain-language findings from a :class:`TelemetryComparison`."""
    a, b = comparison.driver_a, comparison.driver_b
    sa, sb = comparison.stats_a, comparison.stats_b
    lines = [
        f"Telemetry compares {a}'s lap {comparison.lap_number_a} "
        f"({format_lap_time(comparison.lap_time_a_s)}) with {b}'s lap "
        f"{comparison.lap_number_b} ({format_lap_time(comparison.lap_time_b_s)})."
    ]
    metrics = [
        ("Top speed", "km/h", "top_speed_kmh", "higher peak speed", 1),
        ("Minimum speed", "km/h", "min_speed_kmh", "carries more speed through the slowest corner", 1),
        ("Full-throttle share", "% of samples", "full_throttle_pct", "more time at full throttle", 1),
        ("Braking share", "% of samples", "braking_pct", "more time on the brakes", 1),
        ("Peak engine speed", "rpm", "max_rpm", "higher revs", 0),
        ("Gear changes", "shifts", "gear_changes", "more shifts", 0),
    ]
    for label, unit, key, meaning, decimals in metrics:
        sentence = _compare_metric(label, unit, a, b, sa[key], sb[key], meaning, decimals)
        if sentence:
            lines.append(sentence)

    aligned = comparison.aligned
    if "Speed_Delta" in aligned.columns and not aligned.empty:
        share_a = float((aligned["Speed_Delta"] > 0).mean() * 100)
        lines.append(
            f"Across {len(aligned)} distance-matched samples, {a} was faster than {b} "
            f"over {share_a:.0f}% of the lap distance."
        )
        segments = mini_sector_dominance(aligned, a, b)
        if not segments.empty:
            won_a = int((segments["Faster"] == a).sum())
            won_b = int((segments["Faster"] == b).sum())
            lines.append(
                f"Mini-sector dominance: {a} won {won_a} and {b} won {won_b} of "
                f"{len(segments)} equal-length mini-sectors (by mean speed)."
            )

    corners = corner_comparison(comparison)
    if not corners.empty and corners["ApexDelta"].notna().any():
        best_a = corners.loc[corners["ApexDelta"].idxmax()]
        best_b = corners.loc[corners["ApexDelta"].idxmin()]
        if best_a["ApexDelta"] > 0:
            lines.append(
                f"Biggest apex-speed advantage for {a}: corner {int(best_a['Corner'])} "
                f"(~{best_a['Distance_m']:.0f} m), {best_a['ApexDelta']:+.1f} km/h."
            )
        if best_b["ApexDelta"] < 0:
            lines.append(
                f"Biggest apex-speed advantage for {b}: corner {int(best_b['Corner'])} "
                f"(~{best_b['Distance_m']:.0f} m), {-best_b['ApexDelta']:+.1f} km/h."
            )
    return lines


# --------------------------------------------------------------------------- #
# Corner analysis
# --------------------------------------------------------------------------- #
CORNER_COLUMNS = ["Corner", "Distance_m", "ApexSpeed", "BrakeDistance_m", "FullThrottleDistance_m"]


def detect_corners(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Find the corners of a lap as local speed minima.

    A corner is a speed minimum that follows a drop of at least
    ``config.CORNER_MIN_SPEED_DROP_KMH`` from the preceding peak, and that is at
    least ``config.CORNER_MIN_SEPARATION_M`` away from the previous corner. These
    are **detected** corners, numbered in lap order; they do not match official
    turn numbers (chicanes may be one corner, slow straights may add extras).

    Returns:
        One row per corner: ``Corner``, ``Distance_m`` and ``ApexSpeed`` (km/h) of
        the apex, ``BrakeDistance_m`` (where the braking leading into the corner
        starts, NaN if there is no brake channel or no braking) and
        ``FullThrottleDistance_m`` (where full throttle is first reached after
        the apex, NaN if never).
    """
    speed_col = config.TELEMETRY_CHANNELS["Speed"]["column"]
    if telemetry is None or telemetry.empty or speed_col not in telemetry.columns:
        return pd.DataFrame(columns=CORNER_COLUMNS)

    data = telemetry.dropna(subset=[config.DISTANCE_COLUMN, speed_col]).reset_index(drop=True)
    distance = data[config.DISTANCE_COLUMN].to_numpy(dtype=float)
    speed = data[speed_col].to_numpy(dtype=float)
    if len(data) < 5:
        return pd.DataFrame(columns=CORNER_COLUMNS)

    half = max(2, len(data) // 60)  # local-minimum window, scales with sampling density
    candidates: List[int] = []
    for i in range(len(data)):
        window = speed[max(0, i - half): i + half + 1]
        if speed[i] > window.min():
            continue
        behind = (distance >= distance[i] - config.CORNER_BRAKE_SEARCH_M) & (distance <= distance[i])
        if speed[behind].max() - speed[i] >= config.CORNER_MIN_SPEED_DROP_KMH:
            candidates.append(i)

    kept: List[int] = []
    for i in candidates:  # enforce separation, keeping the slower apex of two close minima
        if kept and distance[i] - distance[kept[-1]] < config.CORNER_MIN_SEPARATION_M:
            if speed[i] < speed[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(i)

    brake_col = config.TELEMETRY_CHANNELS["Brake"]["column"]
    throttle_col = config.TELEMETRY_CHANNELS["Throttle"]["column"]
    rows = []
    for number, i in enumerate(kept, start=1):
        apex = distance[i]
        previous = distance[kept[number - 2]] if number > 1 else -np.inf
        following = distance[kept[number]] if number < len(kept) else np.inf

        brake_at = float("nan")
        if brake_col in data.columns:
            low = max(apex - config.CORNER_BRAKE_SEARCH_M, previous)
            zone = (distance > low) & (distance <= apex) & (data[brake_col].to_numpy(dtype=float) > 0)
            if zone.any():
                brake_at = float(distance[zone][0])

        throttle_at = float("nan")
        if throttle_col in data.columns:
            high = min(apex + config.CORNER_THROTTLE_SEARCH_M, following)
            zone = (
                (distance >= apex)
                & (distance < high)
                & (data[throttle_col].to_numpy(dtype=float) >= config.FULL_THROTTLE_THRESHOLD_PCT)
            )
            if zone.any():
                throttle_at = float(distance[zone][0])

        rows.append(
            {
                "Corner": number,
                "Distance_m": float(apex),
                "ApexSpeed": float(speed[i]),
                "BrakeDistance_m": brake_at,
                "FullThrottleDistance_m": throttle_at,
            }
        )
    return pd.DataFrame(rows, columns=CORNER_COLUMNS)


def corner_comparison(comparison: TelemetryComparison) -> pd.DataFrame:
    """Compare the two drivers corner by corner.

    Corners are detected on driver A's lap; driver B's matching corner is the one
    whose apex lies within ``config.CORNER_MATCH_WINDOW_M`` of A's. Distances are
    integrated from speed, so they drift slightly between laps.

    Returns:
        ``Corner``, ``Distance_m`` (A's apex), ``ApexA``/``ApexB``/``ApexDelta``
        (km/h, A - B), ``BrakeA``/``BrakeB`` (distance where braking starts, m),
        ``BrakeLater`` (driver who brakes later, or ``"-"``), ``ThrottleA``/
        ``ThrottleB`` (distance of first full throttle, m) and ``EarlierOnThrottle``.
        Empty if no corners were detected.
    """
    a, b = comparison.driver_a, comparison.driver_b
    corners_a = detect_corners(comparison.telemetry_a)
    corners_b = detect_corners(comparison.telemetry_b)
    rows = []
    for _, ca in corners_a.iterrows():
        match = None
        if not corners_b.empty:
            gaps = (corners_b["Distance_m"] - ca["Distance_m"]).abs()
            if gaps.min() <= config.CORNER_MATCH_WINDOW_M:
                match = corners_b.loc[gaps.idxmin()]

        def pick(column: str) -> float:
            return float("nan") if match is None else float(match[column])

        apex_b = pick("ApexSpeed")
        brake_b = pick("BrakeDistance_m")
        throttle_b = pick("FullThrottleDistance_m")
        brake_later = "-"
        if not (np.isnan(ca["BrakeDistance_m"]) or np.isnan(brake_b)):
            # Braking start is measured along the lap relative to each apex, so compare the
            # distance *to* the apex: a shorter braking zone means a later brake point.
            zone_a = ca["Distance_m"] - ca["BrakeDistance_m"]
            zone_b = (match["Distance_m"] - brake_b) if match is not None else float("nan")
            if abs(zone_a - zone_b) >= 1.0:
                brake_later = a if zone_a < zone_b else b
        earlier = "-"
        if not (np.isnan(ca["FullThrottleDistance_m"]) or np.isnan(throttle_b)):
            run_a = ca["FullThrottleDistance_m"] - ca["Distance_m"]
            run_b = (throttle_b - match["Distance_m"]) if match is not None else float("nan")
            if abs(run_a - run_b) >= 1.0:
                earlier = a if run_a < run_b else b
        rows.append(
            {
                "Corner": int(ca["Corner"]),
                "Distance_m": float(ca["Distance_m"]),
                "ApexA": float(ca["ApexSpeed"]),
                "ApexB": apex_b,
                "ApexDelta": float(ca["ApexSpeed"]) - apex_b if not np.isnan(apex_b) else float("nan"),
                "BrakeA": float(ca["BrakeDistance_m"]),
                "BrakeB": brake_b,
                "BrakeLater": brake_later,
                "ThrottleA": float(ca["FullThrottleDistance_m"]),
                "ThrottleB": throttle_b,
                "EarlierOnThrottle": earlier,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Corner", "Distance_m", "ApexA", "ApexB", "ApexDelta", "BrakeA", "BrakeB",
            "BrakeLater", "ThrottleA", "ThrottleB", "EarlierOnThrottle",
        ],
    )


# --------------------------------------------------------------------------- #
# Mini-sector dominance
# --------------------------------------------------------------------------- #
def assign_segments(distance: pd.Series, segments: int = config.DOMINANCE_SEGMENTS) -> np.ndarray:
    """Number the equal-length distance bins (0 .. segments-1) each sample falls into."""
    values = distance.to_numpy(dtype=float)
    edges = np.linspace(values.min(), values.max(), segments + 1)
    return np.clip(np.digitize(values, edges[1:-1]), 0, segments - 1)


def mini_sector_dominance(
    aligned: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    segments: int = config.DOMINANCE_SEGMENTS,
) -> pd.DataFrame:
    """Split the lap into equal-length mini-sectors and find who was faster in each.

    "Faster" means the higher mean speed over the mini-sector, from the
    distance-aligned samples (no interpolation).

    Returns:
        ``Segment``, ``StartDistance_m``, ``EndDistance_m``, ``MeanSpeedDelta``
        (km/h, A - B) and ``Faster`` (driver code or ``"Tie"``). Empty if there is
        no aligned speed data.
    """
    if aligned.empty or "Speed_Delta" not in aligned.columns:
        return pd.DataFrame(columns=["Segment", "StartDistance_m", "EndDistance_m", "MeanSpeedDelta", "Faster"])
    frame = aligned.dropna(subset=["Speed_Delta"]).copy()
    frame["Segment"] = assign_segments(frame[config.DISTANCE_COLUMN], segments)
    grouped = frame.groupby("Segment")
    out = pd.DataFrame(
        {
            "StartDistance_m": grouped[config.DISTANCE_COLUMN].min(),
            "EndDistance_m": grouped[config.DISTANCE_COLUMN].max(),
            "MeanSpeedDelta": grouped["Speed_Delta"].mean(),
        }
    ).reset_index()
    out["Faster"] = [
        "Tie" if abs(d) < 0.05 else (driver_a if d > 0 else driver_b) for d in out["MeanSpeedDelta"]
    ]
    return out
