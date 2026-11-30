"""Streamlit dashboard for the F1 Lap Time and Telemetry Analyzer.

Run from the project root with::

    streamlit run app/main.py

Workflow: pick a data source (OpenF1, FastF1 or demo), season, Grand Prix and
session in the sidebar, press
"Load session", then choose two drivers. Results appear in four tabs:
Lap Times, Sectors, Telemetry and Summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any, List, Optional, Tuple  # noqa: E402

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import config  # noqa: E402
from src import (  # noqa: E402
    data_loader,
    lap_analysis,
    sector_analysis,
    styling,
    telemetry_analysis,
    ui,
    visualizations,
)

TARGET_KEY = "loaded_target"
SessionTarget = Tuple[str, int, int, str]  # (data source, year, round, session type)


# --------------------------------------------------------------------------- #
# Cached data access
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, ttl=config.SCHEDULE_CACHE_TTL_SECONDS)
def cached_grands_prix(source: str, year: int) -> List[Tuple[int, str]]:
    """Cached list of ``(round, event name)`` for a season."""
    return data_loader.list_grands_prix(year, source)


@st.cache_data(show_spinner=False, ttl=config.SCHEDULE_CACHE_TTL_SECONDS)
def cached_session_types(source: str, year: int, round_number: int) -> List[str]:
    """Cached session names held at a Grand Prix weekend."""
    return data_loader.available_session_types(year, round_number, source)


@st.cache_resource(
    show_spinner="Loading session data (the first load can take a minute)...",
    max_entries=config.MAX_CACHED_SESSIONS,
)
def cached_session(source: str, year: int, round_number: int, session_type: str) -> Any:
    """Load (and keep in memory) a session from the chosen data source."""
    return data_loader.load_session(year, round_number, session_type, source=source)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_session_selector() -> Optional[SessionTarget]:
    """Sidebar controls for data source, season, Grand Prix and session.

    Returns the target that was loaded with the "Load session" button, if any.
    """
    st.sidebar.header("1. Choose a session")
    sources = list(config.DATA_SOURCES)
    source = st.sidebar.selectbox(
        "Data source",
        sources,
        index=sources.index(data_loader.resolve_source(None)),
        format_func=lambda key: config.DATA_SOURCES[key],
        help="OpenF1 is free. FastF1 needs a paid F1TV Access subscription. "
        "Demo uses invented data and works offline.",
    )

    seasons = data_loader.seasons_for(source)
    default_season = config.DEFAULT_SEASON if config.DEFAULT_SEASON in seasons else seasons[0]
    year = st.sidebar.selectbox("Season", seasons, index=seasons.index(default_season))

    try:
        grands_prix = cached_grands_prix(source, year)
    except data_loader.SessionLoadError as exc:
        st.sidebar.error(str(exc))
        st.stop()
    grand_prix = st.sidebar.selectbox(
        "Grand Prix", grands_prix, format_func=lambda gp: f"R{gp[0]:02d} - {gp[1]}"
    )

    try:
        session_types = cached_session_types(source, year, grand_prix[0])
    except data_loader.SessionLoadError:
        session_types = list(config.SESSION_TYPES)
    default_index = (
        session_types.index(config.DEFAULT_SESSION_TYPE)
        if config.DEFAULT_SESSION_TYPE in session_types
        else 0
    )
    session_type = st.sidebar.selectbox("Session", session_types, index=default_index)

    if st.sidebar.button("Load session", type="primary"):
        st.session_state[TARGET_KEY] = (source, year, grand_prix[0], session_type)
    return st.session_state.get(TARGET_KEY)


def render_driver_selector(session: Any) -> Tuple[str, str]:
    """Sidebar driver pickers; stops the script on invalid choices."""
    drivers = data_loader.get_available_drivers(session)
    if len(drivers) < 2:
        st.error("This session has fewer than two drivers with lap data, so nothing can be compared.")
        st.stop()
    labels = data_loader.get_driver_labels(session)

    favourite = config.FAVOURITE_DRIVER.strip().upper()
    first_index = drivers.index(favourite) if favourite in drivers else 0
    second_index = 1 if first_index != 1 else 0

    st.sidebar.header("2. Choose drivers")
    first = st.sidebar.selectbox(
        "Driver 1", drivers, index=first_index, format_func=lambda d: labels.get(d, d)
    )
    second = st.sidebar.selectbox(
        "Driver 2", drivers, index=second_index, format_func=lambda d: labels.get(d, d)
    )
    try:
        driver_a, driver_b = data_loader.validate_drivers(session, [first, second])
    except data_loader.InvalidDriverError as exc:
        st.warning(str(exc))
        st.stop()
    return driver_a, driver_b


def render_filter_options() -> Tuple[bool, bool]:
    """Sidebar lap-validity filters."""
    st.sidebar.header("3. Lap filters")
    exclude_pit = st.sidebar.checkbox(
        "Exclude in/out laps", value=True, help="Drop laps that start or end in the pits."
    )
    accurate_only = st.sidebar.checkbox(
        "Accurate laps only",
        value=False,
        help="Keep only laps FastF1 flags as accurate (no neutralisation or timing gaps).",
    )
    return exclude_pit, accurate_only


# --------------------------------------------------------------------------- #
# Display helpers
# --------------------------------------------------------------------------- #
def _lap_delta_table(deltas: pd.DataFrame, driver_a: str, driver_b: str) -> pd.DataFrame:
    table = deltas.rename(
        columns={
            "LapNumber": "Lap",
            "LapTimeA": f"{driver_a} (s)",
            "LapTimeB": f"{driver_b} (s)",
            "Delta": f"Delta {driver_a}-{driver_b} (s)",
        }
    )
    return table.round(3)


def _sector_summary_table(summary: pd.DataFrame, driver_a: str, driver_b: str) -> pd.DataFrame:
    table = summary.rename(
        columns={
            "Best_A": f"Best {driver_a} (s)",
            "Best_B": f"Best {driver_b} (s)",
            "Best_Delta": "Best delta (s)",
            "Best_Advantage": "Best advantage",
            "Avg_A": f"Avg {driver_a} (s)",
            "Avg_B": f"Avg {driver_b} (s)",
            "Avg_Delta": "Avg delta (s)",
            "Avg_Advantage": "Avg advantage",
            "LapsFaster_A": f"Laps {driver_a} faster",
            "LapsFaster_B": f"Laps {driver_b} faster",
            "LapsTied": "Laps tied",
        }
    )
    return table.round(3)


def _bullets(lines: List[str]) -> None:
    st.markdown("\n".join(f"- {line}" for line in lines))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Render the dashboard."""
    st.set_page_config(page_title=config.APP_TITLE, page_icon=config.APP_ICON, layout="wide")
    st.markdown(ui.global_css(), unsafe_allow_html=True)
    st.markdown(ui.hero_html(config.APP_TITLE, config.APP_TAGLINE), unsafe_allow_html=True)
    footer = ui.footer_html(config.BUILDER_NAME, config.BUILDER_TAGLINE)

    target = render_session_selector()
    if target is None:
        st.info("Choose a season, Grand Prix and session in the sidebar, then press **Load session**.")
        st.markdown(footer, unsafe_allow_html=True)
        return

    try:
        session = cached_session(*target)
    except data_loader.SessionLoadError as exc:
        st.error(str(exc))
        return

    session_label = data_loader.describe_session(session)
    st.subheader(session_label)
    if target[0] == "demo":
        st.warning(
            "Demo mode: every driver, lap time and telemetry trace here is synthetic "
            "(invented). Switch the data source to OpenF1 for real data."
        )

    driver_a, driver_b = render_driver_selector(session)
    exclude_pit, accurate_only = render_filter_options()

    laps = session.laps
    valid_a = lap_analysis.get_valid_laps(
        laps, driver_a, exclude_pit_laps=exclude_pit, accurate_only=accurate_only
    )
    valid_b = lap_analysis.get_valid_laps(
        laps, driver_b, exclude_pit_laps=exclude_pit, accurate_only=accurate_only
    )
    without_laps = [d for d, v in ((driver_a, valid_a), (driver_b, valid_b)) if v.empty]
    if without_laps:
        st.error(
            f"No valid laps for {', '.join(without_laps)} with the current filters. "
            "Turn off 'Accurate laps only' or include in/out laps, or pick other drivers."
        )
        return

    common_laps = sorted(
        set(valid_a["LapNumber"].astype(int)) & set(valid_b["LapNumber"].astype(int))
    )
    lap_choice = st.sidebar.selectbox(
        "Telemetry lap",
        [None] + common_laps,
        format_func=lambda n: "Fastest lap of each driver" if n is None else f"Lap {n}",
        help="Compare each driver's fastest valid lap, or the same lap number for both.",
    )

    stats_a = lap_analysis.compute_lap_stats(valid_a, driver_a)
    stats_b = lap_analysis.compute_lap_stats(valid_b, driver_b)
    deltas = lap_analysis.compute_lap_deltas(valid_a, valid_b, driver_a, driver_b)
    colors = styling.resolve_driver_colors(session, driver_a, driver_b)

    sectors_available = sector_analysis.has_sector_data(valid_a) or sector_analysis.has_sector_data(
        valid_b
    )
    per_lap_sectors = sector_summary = None
    theoretical_a = theoretical_b = float("nan")
    if sectors_available:
        per_lap_sectors = sector_analysis.compare_sectors_by_lap(valid_a, valid_b, driver_a, driver_b)
        sector_summary = sector_analysis.overall_sector_summary(
            valid_a, valid_b, driver_a, driver_b, per_lap_sectors
        )
        theoretical_a = sector_analysis.theoretical_best_lap(valid_a)
        theoretical_b = sector_analysis.theoretical_best_lap(valid_b)

    telemetry: Optional[telemetry_analysis.TelemetryComparison] = None
    telemetry_error = ""
    try:
        telemetry = telemetry_analysis.build_telemetry_comparison(
            laps,
            driver_a,
            driver_b,
            lap_choice,
            exclude_pit_laps=exclude_pit,
            accurate_only=accurate_only,
        )
    except (
        telemetry_analysis.TelemetryUnavailableError,
        lap_analysis.NoValidLapsError,
    ) as exc:
        telemetry_error = str(exc)

    labels = data_loader.get_driver_labels(session)
    card_a, card_b = st.columns(2)
    for column, code, colour, stats, theoretical in (
        (card_a, driver_a, colors[0], stats_a, theoretical_a),
        (card_b, driver_b, colors[1], stats_b, theoretical_b),
    ):
        full_name = labels.get(code, code).split(" - ", 1)[-1] if " - " in labels.get(code, "") else ""
        column.markdown(
            ui.driver_card_html(
                code,
                colour,
                full_name=full_name,
                team=styling.team_name(session, code),
                fastest_s=stats.fastest_s,
                theoretical_s=None if pd.isna(theoretical) else theoretical,
                laps=stats.lap_count,
            ),
            unsafe_allow_html=True,
        )

    tab_laps, tab_sectors, tab_telemetry, tab_summary = st.tabs(
        ["Lap Times", "Sectors", "Telemetry", "Summary"]
    )

    with tab_laps:
        st.dataframe(
            lap_analysis.lap_stats_table([stats_a, stats_b], formatted=True), hide_index=True
        )
       
        st.pyplot(
            visualizations.plot_lap_times(
                lap_analysis.lap_progression(valid_a),
                lap_analysis.lap_progression(valid_b),
                driver_a,
                driver_b,
                colors=colors,
                session_label=session_label,
            ),
            use_container_width=False,
        )

        stints_a = lap_analysis.stint_summary(valid_a)
        stints_b = lap_analysis.stint_summary(valid_b)
        if not (stints_a.empty and stints_b.empty):
            st.markdown("**Tyre stints** (valid laps only)")
            for code, colour, stints in ((driver_a, colors[0], stints_a), (driver_b, colors[1], stints_b)):
                if not stints.empty:
                    st.markdown(
                        ui.stint_strip_html(code, colour, stints.to_dict("records")),
                        unsafe_allow_html=True,
                    )
            with st.expander("Stint pace table"):
                for code, stints in ((driver_a, stints_a), (driver_b, stints_b)):
                    if not stints.empty:
                        st.markdown(f"**{code}**")
                        st.dataframe(
                            stints.rename(
                                columns={
                                    "Best_s": "Best (s)",
                                    "Avg_s": "Average (s)",
                                    "TrendSPerLap": "Pace trend (s/lap)",
                                }
                            ).round(3),
                            hide_index=True,
                        )
                st.caption(
                    "Pace trend is the slope of lap time over the stint. It mixes tyre wear with "
                    "fuel burn, traffic and track evolution, so read it as a hint, not a verdict."
                )
        if deltas.empty:
            st.info(
                f"{driver_a} and {driver_b} have no valid laps with the same lap number, "
                "so a lap-by-lap delta cannot be drawn."
            )
        else:
            st.pyplot(
                visualizations.plot_lap_delta(
                    deltas,
                    driver_a,
                    driver_b,
                    colors=colors,
                    session_label=session_label,
                ),
                use_container_width=False,
            )

            with st.expander("Lap-by-lap data"):
                table = _lap_delta_table(deltas, driver_a, driver_b)
                st.dataframe(table, hide_index=True)
                st.download_button(
                    "Download lap deltas (CSV)",
                    data=table.to_csv(index=False).encode("utf-8"),
                    file_name=f"{driver_a}_vs_{driver_b}_lap_deltas.csv",
                    mime="text/csv",
                )

    with tab_sectors:
        if not sectors_available:
            st.info(
                "Sector times are not available for these drivers in this session, "
                "so the sector comparison is skipped."
            )
        else:
            st.markdown("**Timing screen**")
            session_best = sector_analysis.session_best_sectors(
                laps, exclude_pit_laps=exclude_pit, accurate_only=accurate_only
            )
            st.markdown(ui.timing_key_html(), unsafe_allow_html=True)
            for code, colour, valid in ((driver_a, colors[0], valid_a), (driver_b, colors[1], valid_b)):
                st.markdown(
                    ui.timing_row_html(code, colour, sector_analysis.sector_timing_cells(valid, session_best)),
                    unsafe_allow_html=True,
                )
            left, right = st.columns(2)
            left.metric(f"{driver_a} theoretical best lap", lap_analysis.format_lap_time(theoretical_a))
            right.metric(f"{driver_b} theoretical best lap", lap_analysis.format_lap_time(theoretical_b))
            metric = st.radio(
                "Sector metric",
                ["Best", "Avg"],
                horizontal=True,
                format_func=lambda m: "Best sector times" if m == "Best" else "Average sector times",
            )

            st.pyplot(
                visualizations.plot_sector_comparison(
                    sector_summary,
                    driver_a,
                    driver_b,
                    metric=metric,
                    colors=colors,
                    session_label=session_label,
                ),
                use_container_width=False,
            )

            st.dataframe(_sector_summary_table(sector_summary, driver_a, driver_b), hide_index=True)
            with st.expander("Lap-by-lap sector comparison"):
                st.dataframe(per_lap_sectors.round(3), hide_index=True)

    with tab_telemetry:
        if telemetry is None:
            st.warning(
                f"Telemetry is unavailable for this selection: {telemetry_error}\n\n"
                "Lap-time and sector analysis are unaffected."
            )
        else:
            st.caption(
                f"{driver_a}: lap {telemetry.lap_number_a} "
                f"({lap_analysis.format_lap_time(telemetry.lap_time_a_s)})  |  "
                f"{driver_b}: lap {telemetry.lap_number_b} "
                f"({lap_analysis.format_lap_time(telemetry.lap_time_b_s)}). "
                "Distance is integrated from speed, so traces can drift slightly between laps."
            )
            absent = sorted(
                set(telemetry_analysis.missing_channels(telemetry.telemetry_a))
                & set(telemetry_analysis.missing_channels(telemetry.telemetry_b))
            )
            if absent:
                st.info(f"Not available for either driver (skipped): {', '.join(absent)}.")
            if visualizations.has_track_position(telemetry.aligned):
                map_col, score_col = st.columns([3, 2])
                with map_col:
                    
                    st.pyplot(
                        visualizations.plot_track_dominance(
                            telemetry.aligned,
                            driver_a,
                            driver_b,
                            colors=colors,
                            session_label=session_label,
                        ),
                        use_container_width=False,
                    )

                with score_col:
                    dominance = telemetry_analysis.mini_sector_dominance(
                        telemetry.aligned, driver_a, driver_b
                    )
                    st.markdown("**Mini-sector dominance**")
                    total = len(dominance)
                    for code in (driver_a, driver_b):
                        st.metric(f"{code} faster in", f"{int((dominance['Faster'] == code).sum())} / {total}")
                    st.metric("Level", f"{int((dominance['Faster'] == 'Tie').sum())} / {total}")
                    st.caption(
                        f"The lap is cut into {total} equal-length mini-sectors; the winner of each "
                        "is the driver with the higher mean speed there."
                    )
            elif not telemetry.aligned.empty:
                st.caption(
                    "Track map unavailable: this source gave no track-position data for the lap "
                    "(it is available with the OpenF1 and demo sources)."
                )
            if not telemetry.aligned.empty:

                st.pyplot(
                    visualizations.plot_speed_delta(
                        telemetry.aligned,
                        driver_a,
                        driver_b,
                        colors=colors,
                        session_label=session_label,
                    ),
                    use_container_width=False,
                )

            corners = telemetry_analysis.detect_corners(telemetry.telemetry_a)
            for figure in visualizations.plot_all_telemetry(
                telemetry.telemetry_a,
                telemetry.telemetry_b,
                driver_a,
                driver_b,
                colors=colors,
                corners=corners,
                session_label=session_label,
            ).values():
                st.pyplot(figure, use_container_width=False)

            corner_table = telemetry_analysis.corner_comparison(telemetry)
            if not corner_table.empty:
                with st.expander("Corner-by-corner: apex speed, brake point, throttle pick-up"):
                    st.dataframe(
                        corner_table.rename(
                            columns={
                                "Distance_m": "Apex (m)",
                                "ApexA": f"Apex {driver_a} (km/h)",
                                "ApexB": f"Apex {driver_b} (km/h)",
                                "ApexDelta": "Apex delta (km/h)",
                                "BrakeA": f"Brake on {driver_a} (m)",
                                "BrakeB": f"Brake on {driver_b} (m)",
                                "BrakeLater": "Brakes later",
                                "ThrottleA": f"Full throttle {driver_a} (m)",
                                "ThrottleB": f"Full throttle {driver_b} (m)",
                                "EarlierOnThrottle": "Earlier on throttle",
                            }
                        ).round(1),
                        hide_index=True,
                    )
                    st.caption(
                        "Corners are detected from speed minima and numbered in lap order (C1, C2, ...); "
                        "they do not match official turn numbers. Distances are integrated from speed, "
                        "so small offsets between the two laps are expected."
                    )

    with tab_summary:
        st.markdown(f"### {driver_a} vs {driver_b}")
        st.caption("The engineer's debrief")
        st.markdown("**Lap times**")
        _bullets(lap_analysis.summarise_lap_comparison(stats_a, stats_b, deltas))
        st.markdown("**Sectors**")
        if sector_summary is None:
            st.markdown("- Sector times are not available for this session.")
        else:
            _bullets(
                sector_analysis.summarise_sector_comparison(
                    sector_summary, driver_a, driver_b, theoretical_a, theoretical_b
                )
            )
        st.markdown("**Telemetry**")
        if telemetry is None:
            st.markdown(f"- Telemetry is unavailable: {telemetry_error}")
        else:
            _bullets(telemetry_analysis.summarise_telemetry_comparison(telemetry))
        st.caption(
            "Findings compare only the laps that passed the filters in the sidebar. "
            "Differences in fuel load, tyres and traffic are not accounted for."
        )

    st.markdown(footer, unsafe_allow_html=True)


main()
