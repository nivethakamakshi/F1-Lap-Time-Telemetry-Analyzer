"""Matplotlib / Seaborn plot builders with a dark "pit wall" look.

Every public ``plot_*`` function returns a :class:`matplotlib.figure.Figure` and,
unless ``save=False``, also writes a PNG to ``config.PLOTS_DIR`` (or
``output_dir``). Figures are created through the object-oriented API (not
``pyplot``) so they never accumulate in global state and work in any backend.

Driver colours come from the ``colors`` argument (usually the drivers' team
colours, see :func:`src.styling.resolve_driver_colors`) and default to
``config.DRIVER_COLORS``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

import config
from src.telemetry_analysis import POSITION_COLUMNS, assign_segments

PathLike = Union[Path, str]
Colors = Optional[Tuple[str, str]]



def apply_style() -> None:
    """Apply the project-wide dark Seaborn/Matplotlib theme."""
    sns.set_theme(
        style="darkgrid",
        context="paper",
        font_scale=0.8,
        rc={
            "figure.facecolor": config.THEME_BACKGROUND,
            "axes.facecolor": config.THEME_PANEL,
            "axes.edgecolor": config.THEME_PANEL_BORDER,
            "axes.labelcolor": config.THEME_TEXT,
            "axes.titlecolor": config.THEME_TEXT,
            "axes.titlesize": config.TITLE_FONT_SIZE,
            "axes.labelsize": config.LABEL_FONT_SIZE,
            "xtick.color": config.THEME_MUTED,
            "ytick.color": config.THEME_MUTED,
            "xtick.labelsize": config.TICK_FONT_SIZE,
            "ytick.labelsize": config.TICK_FONT_SIZE,
            "text.color": config.THEME_TEXT,
            "legend.fontsize": config.LEGEND_FONT_SIZE,
            "legend.title_fontsize": config.LEGEND_FONT_SIZE,
            "grid.color": config.THEME_PANEL_BORDER,
            "grid.linewidth": 0.8,
            "legend.facecolor": config.THEME_PANEL,
            "legend.edgecolor": config.THEME_PANEL_BORDER,
            "savefig.facecolor": config.THEME_BACKGROUND,
        },
    )



def _pair(colors: Colors) -> Tuple[str, str]:
    return tuple(colors) if colors else config.DRIVER_COLORS  # type: ignore[return-value]


def _palette(driver_a: str, driver_b: str, colors: Colors) -> Dict[str, str]:
    first, second = _pair(colors)
    return {driver_a: first, driver_b: second}


def _new_axes(figsize: Tuple[float, float]) -> Tuple[Figure, Axes]:
    apply_style()
    fig = Figure(figsize=figsize, layout="constrained")
    return fig, fig.subplots()



def _decorate(
    ax: Axes,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    session_label: str,
    legend_title: Optional[str] = "Driver",
) -> None:
    """Apply title, axis labels and legend consistently."""
    full_title = f"{title}\n{session_label}" if session_label else title

    ax.set_title(
        full_title,
        fontsize=config.TITLE_FONT_SIZE,
        fontweight="bold",
        loc="left",
    )
    ax.set_xlabel(xlabel, fontsize=config.LABEL_FONT_SIZE)
    ax.set_ylabel(ylabel, fontsize=config.LABEL_FONT_SIZE)

    legend = ax.get_legend()

    if legend is None:
        legend = ax.legend(title=legend_title, loc="best")

    if legend is not None:
        if legend_title is not None:
            legend.set_title(legend_title)
            legend.get_title().set_fontsize(config.LEGEND_FONT_SIZE)

        for text in legend.get_texts():
            text.set_fontsize(config.LEGEND_FONT_SIZE)



def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "plot"


def save_figure(
    fig: Figure, filename: str, output_dir: Optional[PathLike] = None
) -> Path:
    """Save ``fig`` as a PNG and return the written path.

    Raises:
        OSError: If the output directory cannot be created or written.
    """
    directory = Path(output_dir) if output_dir is not None else config.PLOTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_slug(filename)}.png"
    fig.savefig(path, dpi=config.FIGURE_DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    return path


def _finish(
    fig: Figure,
    kind: str,
    driver_a: str,
    driver_b: str,
    session_label: str,
    save: bool,
    output_dir: Optional[PathLike],
) -> Figure:
    if save:
        save_figure(fig, f"{session_label}_{driver_a}_vs_{driver_b}_{kind}", output_dir)
    return fig


def _tyre_colour(compound: object) -> str:
    return config.TYRE_COLOURS.get(str(compound).upper(), config.UNKNOWN_TYRE_COLOUR)


def plot_lap_times(
    progression_a: pd.DataFrame,
    progression_b: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    *,
    colors: Colors = None,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Figure:
    """Line graph of lap time (s) against lap number for two drivers.

    Lines use the driver colours. When the laps carry tyre information, each
    lap's marker is filled with the broadcast tyre-compound colour (red soft,
    yellow medium, white hard, green intermediate, blue wet) and outlined in the
    driver's colour.

    Raises:
        ValueError: If both progression frames are empty.
    """
    if progression_a.empty and progression_b.empty:
        raise ValueError("Cannot plot lap times: neither driver has valid laps.")
    palette = _palette(driver_a, driver_b, colors)
    fig, ax = _new_axes(config.FIGSIZE_LAPS)

    compounds_seen: Dict[str, str] = {}
    for name, frame in ((driver_a, progression_a), (driver_b, progression_b)):
        if frame.empty:
            continue
        ax.plot(
            frame["LapNumber"],
            frame["LapTimeSeconds"],
            color=palette[name],
            linewidth=config.LINE_WIDTH,
            label=name,
            zorder=2,
        )
        if "Compound" in frame.columns:
            fills = [_tyre_colour(c) for c in frame["Compound"]]
            for compound in frame["Compound"].dropna().astype(str).str.upper().unique():
                compounds_seen[compound] = _tyre_colour(compound)
        else:
            fills = [palette[name]] * len(frame)
        ax.scatter(
            frame["LapNumber"],
            frame["LapTimeSeconds"],
            s=config.MARKER_SIZE**2 * 2.2,
            c=fills,
            edgecolors=palette[name],
            linewidths=1.6,
            zorder=3,
        )

    ax.legend(title="Driver", loc="upper left")  # tyre legend goes top right, so they never overlap
    _decorate(
        ax,
        title=f"Lap Time Progression: {driver_a} vs {driver_b}",
        xlabel="Lap number (-)",
        ylabel="Lap time (s)",
        session_label=session_label,
    )
    if compounds_seen:
        handles = [
            Line2D([], [], marker="o", linestyle="", markerfacecolor=colour,
                   markeredgecolor=config.THEME_MUTED, markersize=5, label=name.title())
            for name, colour in compounds_seen.items()
        ]
        tyre_legend = Legend(ax, handles, [h.get_label() for h in handles], title="Tyre", loc="upper right")
        ax.add_artist(tyre_legend)
    return _finish(fig, "lap_times", driver_a, driver_b, session_label, save, output_dir)


def plot_lap_delta(
    deltas: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    *,
    colors: Colors = None,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Figure:
    """Bar chart of the per-lap time difference ``A - B`` (negative: A quicker).

    Raises:
        ValueError: If there are no common laps to plot.
    """
    if deltas.empty:
        raise ValueError("Cannot plot lap deltas: the drivers share no valid lap numbers.")
    first, second = _pair(colors)
    bar_colors = [first if d < 0 else second for d in deltas["Delta"]]
    fig, ax = _new_axes(config.FIGSIZE_LAPS)
    ax.bar(deltas["LapNumber"], deltas["Delta"], color=bar_colors)
    ax.axhline(0, color=config.THEME_TEXT, linewidth=config.LINE_WIDTH / 2)
    ax.legend(
        handles=[
            mpatches.Patch(color=first, label=f"{driver_a} quicker"),
            mpatches.Patch(color=second, label=f"{driver_b} quicker"),
        ],
        title="Faster driver",
        loc="best",
    )
    _decorate(
        ax,
        title=f"Lap Time Delta: {driver_a} - {driver_b}",
        xlabel="Lap number (-)",
        ylabel=f"Delta, {driver_a} - {driver_b} (s)",
        session_label=session_label,
        legend_title=None,
    )
    return _finish(fig, "lap_delta", driver_a, driver_b, session_label, save, output_dir)


def plot_sector_comparison(
    summary: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    *,
    metric: str = "Best",
    colors: Colors = None,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Figure:
    """Grouped bar chart of sector times (s) for two drivers.

    Args:
        summary: Output of :func:`src.sector_analysis.overall_sector_summary`.
        metric: ``"Best"`` (fastest sector) or ``"Avg"`` (mean sector time).

    Raises:
        ValueError: If ``metric`` is unknown or the summary is empty.
    """
    if metric not in ("Best", "Avg"):
        raise ValueError("metric must be 'Best' or 'Avg'.")
    if summary.empty:
        raise ValueError("Cannot plot sectors: the sector summary is empty.")
    long = pd.concat(
        [
            pd.DataFrame(
                {"Sector": summary["Sector"], "Time": summary[f"{metric}_A"], "Driver": driver_a}
            ),
            pd.DataFrame(
                {"Sector": summary["Sector"], "Time": summary[f"{metric}_B"], "Driver": driver_b}
            ),
        ],
        ignore_index=True,
    )
    fig, ax = _new_axes(config.FIGSIZE_SECTORS)
    sns.barplot(
        data=long,
        x="Sector",
        y="Time",
        hue="Driver",
        hue_order=[driver_a, driver_b],
        palette=_palette(driver_a, driver_b, colors),
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(
            container, fmt="%.3f", padding=3, fontsize=config.LABEL_FONT_SIZE - 2,
            color=config.THEME_TEXT,
        )
    label = "Best" if metric == "Best" else "Average"
    _decorate(
        ax,
        title=f"{label} Sector Times: {driver_a} vs {driver_b}",
        xlabel="Sector (-)",
        ylabel="Sector time (s)",
        session_label=session_label,
    )
    return _finish(
        fig, f"sectors_{metric.lower()}", driver_a, driver_b, session_label, save, output_dir
    )


def plot_telemetry_channel(
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    channel: str,
    *,
    colors: Colors = None,
    corners: Optional[pd.DataFrame] = None,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Figure:
    """Overlay one telemetry channel of both drivers against lap distance.

    Args:
        channel: A key of ``config.TELEMETRY_CHANNELS`` (``Speed``, ``Throttle``,
            ``Brake``, ``RPM`` or ``Gear``).
        corners: Optional table with ``Corner`` and ``Distance_m`` columns (see
            :func:`src.telemetry_analysis.detect_corners`); each corner is marked
            with a faint vertical line and its number.

    Raises:
        ValueError: If the channel is unknown or absent from both telemetry frames.
    """
    if channel not in config.TELEMETRY_CHANNELS:
        raise ValueError(
            f"Unknown telemetry channel '{channel}'. "
            f"Choose from: {', '.join(config.TELEMETRY_CHANNELS)}."
        )
    spec = config.TELEMETRY_CHANNELS[channel]
    column = spec["column"]
    drawstyle = "steps-post" if spec["step"] else "default"
    first, second = _pair(colors)

    fig, ax = _new_axes(config.FIGSIZE_TELEMETRY)
    plotted = False
    for name, frame, color in ((driver_a, telemetry_a, first), (driver_b, telemetry_b, second)):
        if column in frame.columns and frame[column].notna().any():
            ax.plot(
                frame[config.DISTANCE_COLUMN],
                frame[column],
                label=name,
                color=color,
                linewidth=config.LINE_WIDTH,
                drawstyle=drawstyle,
            )
            plotted = True
    if not plotted:
        raise ValueError(f"The {channel} channel is not available for either driver.")

    if corners is not None and not corners.empty:
        top = ax.get_ylim()[1]
        for _, corner in corners.iterrows():
            ax.axvline(corner["Distance_m"], color=config.THEME_MUTED, linestyle=":", linewidth=0.9, zorder=0)
            ax.text(
                corner["Distance_m"], top, f" C{int(corner['Corner'])}", color=config.THEME_MUTED,
                fontsize=config.LABEL_FONT_SIZE - 3, va="top", ha="left",
            )

    _decorate(
        ax,
        title=f"{channel} vs Distance: {driver_a} vs {driver_b}",
        xlabel="Distance (m)",
        ylabel=f"{spec['label']} ({spec['unit']})",
        session_label=session_label,
    )
    return _finish(
        fig, f"telemetry_{channel.lower()}", driver_a, driver_b, session_label, save, output_dir
    )


def plot_speed_delta(
    aligned: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    *,
    colors: Colors = None,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Figure:
    """Plot the speed difference ``A - B`` (km/h) along the distance-aligned lap.

    Raises:
        ValueError: If the aligned data has no speed delta.
    """
    if aligned.empty or "Speed_Delta" not in aligned.columns:
        raise ValueError("Cannot plot speed delta: no distance-aligned speed data.")
    first, second = _pair(colors)
    distance = aligned[config.DISTANCE_COLUMN]
    delta = aligned["Speed_Delta"]

    fig, ax = _new_axes(config.FIGSIZE_TELEMETRY)
    ax.plot(distance, delta, color=config.THEME_TEXT, linewidth=config.LINE_WIDTH / 2)
    ax.fill_between(distance, delta, 0, where=delta >= 0, color=first, alpha=0.55)
    ax.fill_between(distance, delta, 0, where=delta < 0, color=second, alpha=0.55)
    ax.axhline(0, color=config.THEME_TEXT, linewidth=config.LINE_WIDTH / 2)
    ax.legend(
        handles=[
            mpatches.Patch(color=first, label=f"{driver_a} faster"),
            mpatches.Patch(color=second, label=f"{driver_b} faster"),
        ],
        title="Faster driver",
        loc="best",
    )
    _decorate(
        ax,
        title=f"Speed Difference ({driver_a} - {driver_b}) vs Distance",
        xlabel="Distance (m)",
        ylabel="Speed difference (km/h)",
        session_label=session_label,
        legend_title=None,
    )
    return _finish(fig, "speed_delta", driver_a, driver_b, session_label, save, output_dir)


def has_track_position(aligned: pd.DataFrame) -> bool:
    """True if the aligned data carries usable track coordinates."""
    return (
        not aligned.empty
        and all(c in aligned.columns for c in POSITION_COLUMNS)
        and bool(aligned[list(POSITION_COLUMNS)].notna().all(axis=1).any())
    )


def plot_track_dominance(
    aligned: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    *,
    colors: Colors = None,
    segments: int = config.DOMINANCE_SEGMENTS,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Figure:
    """Draw the circuit coloured by which driver was faster in each mini-sector.

    The lap is cut into ``segments`` equal-length mini-sectors; each is coloured
    with the colour of the driver whose mean speed was higher there (grey for
    an effective tie). The white dot marks the start of the lap.

    Raises:
        ValueError: If the aligned data has no track position or speed difference.
    """
    if not has_track_position(aligned) or "Speed_Delta" not in aligned.columns:
        raise ValueError(
            "Cannot draw the track map: no track position data for this lap "
            "(available with the OpenF1 and demo sources)."
        )
    first, second = _pair(colors)
    frame = aligned.dropna(subset=["X", "Y", "Speed_Delta"]).sort_values(config.DISTANCE_COLUMN)
    segment_id = assign_segments(frame[config.DISTANCE_COLUMN], segments)
    mean_delta = frame.groupby(segment_id)["Speed_Delta"].mean()

    def segment_colour(seg: int) -> str:
        delta = mean_delta.get(seg, 0.0)
        if abs(delta) < 0.05:
            return config.THEME_MUTED
        return first if delta > 0 else second

    points = frame[["X", "Y"]].to_numpy(dtype=float)
    pieces = np.stack([points[:-1], points[1:]], axis=1)
    line_colors = [segment_colour(int(s)) for s in segment_id[:-1]]

    
    fig, ax = _new_axes(config.FIGSIZE_TRACK)

    ax.add_collection(
        LineCollection(
            pieces,
            colors=config.THEME_PANEL_BORDER,
            linewidths=9,
            capstyle="round",
            zorder=1,
        )
    )
    ax.add_collection(
        LineCollection(
            pieces,
            colors=line_colors,
            linewidths=6,
            capstyle="round",
            zorder=2,
        )
    )

    ax.scatter(
        points[0, 0],
        points[0, 1],
        s=55,
        color="white",
        edgecolors=config.THEME_BACKGROUND,
        zorder=4,
    )

    ax.annotate(
        "START",
        points[0],
        xytext=(8, 8),
        textcoords="offset points",
        color=config.THEME_TEXT,
        fontsize=config.ANNOTATION_FONT_SIZE,
        fontweight="bold",
    )

    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.08)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])

    ax.legend(
        handles=[
            mpatches.Patch(color=first, label=f"{driver_a} faster"),
            mpatches.Patch(color=second, label=f"{driver_b} faster"),
            mpatches.Patch(color=config.THEME_MUTED, label="Level"),
        ],
        title="Mini-sector winner",
        loc="best",
    )
    _decorate(
        ax,
        title=f"Track Dominance: {driver_a} vs {driver_b}",
        xlabel="Track X (relative position)",
        ylabel="Track Y (relative position)",
        session_label=session_label,
        legend_title=None,
    )
    return _finish(fig, "track_dominance", driver_a, driver_b, session_label, save, output_dir)


def plot_all_telemetry(
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    *,
    colors: Colors = None,
    corners: Optional[pd.DataFrame] = None,
    session_label: str = "",
    save: bool = True,
    output_dir: Optional[PathLike] = None,
) -> Dict[str, Figure]:
    """Build an overlay for every configured channel available for at least one driver.

    Channels that are missing for both drivers are skipped (never fabricated).
    """
    figures: Dict[str, Figure] = {}
    for channel in config.TELEMETRY_CHANNELS:
        try:
            figures[channel] = plot_telemetry_channel(
                telemetry_a,
                telemetry_b,
                driver_a,
                driver_b,
                channel,
                colors=colors,
                corners=corners,
                session_label=session_label,
                save=save,
                output_dir=output_dir,
            )
        except ValueError:
            continue
    return figures
