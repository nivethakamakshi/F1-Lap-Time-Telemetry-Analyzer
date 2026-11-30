"""Tests for the fan-grade features: team colours, UI snippets, stints, timing-screen
sector colours, corner detection, mini-sector dominance and the track map."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import config
from src import data_loader as dl
from src import lap_analysis as la
from src import sector_analysis as sa
from src import styling, ui
from src import telemetry_analysis as ta
from src import visualizations as viz
from tests.fakes import FakeSession


# --------------------------------------------------------------------------- #
# Colours
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw, expected", [("3671C6", "#3671C6"), ("#ff8000", "#FF8000"), (" e8002d ", "#E8002D")])
def test_normalise_hex_accepts_common_forms(raw, expected):
    assert styling.normalise_hex(raw) == expected


@pytest.mark.parametrize("bad", [None, float("nan"), "", "red", "12345", "#GGGGGG"])
def test_normalise_hex_rejects_garbage(bad):
    assert styling.normalise_hex(bad) is None


def test_luminance_and_lightening():
    assert styling.relative_luminance("#000000") == pytest.approx(0.0)
    assert styling.relative_luminance("#FFFFFF") == pytest.approx(1.0)
    assert styling.lighten("#000000", 0.5) == "#808080"
    assert styling.lighten("#123456", 0.0) == "#123456"
    assert styling.lighten("#123456", 1.0) == "#FFFFFF"


def test_dark_colours_are_made_visible_but_bright_ones_untouched():
    dark = styling.ensure_visible("#101820")
    assert styling.relative_luminance(dark) >= config.TEAM_COLOUR_MIN_LUMINANCE
    assert styling.ensure_visible("#E8002D") == "#E8002D"


def _session_with(rows):
    session = FakeSession()
    session.results = pd.DataFrame(rows)
    return session


def test_team_colours_are_used_for_different_teams():
    session = _session_with([
        {"Abbreviation": "VER", "TeamName": "Red Bull", "TeamColour": "3671C6"},
        {"Abbreviation": "LEC", "TeamName": "Ferrari", "TeamColour": "E8002D"},
    ])
    assert styling.resolve_driver_colors(session, "VER", "LEC") == ("#3671C6", "#E8002D")


def test_teammates_get_a_lightened_second_colour():
    session = _session_with([
        {"Abbreviation": "VER", "TeamName": "Red Bull", "TeamColour": "3671C6"},
        {"Abbreviation": "PER", "TeamName": "Red Bull", "TeamColour": "3671C6"},
    ])
    first, second = styling.resolve_driver_colors(session, "VER", "PER")
    assert first == "#3671C6" and second != first
    assert styling.relative_luminance(second) > styling.relative_luminance(first)
    assert styling.colour_distance(first, second) >= config.SAME_COLOUR_DISTANCE


def test_near_identical_colours_from_different_teams_are_separated():
    session = _session_with([
        {"Abbreviation": "AAA", "TeamName": "One", "TeamColour": "FF0000"},
        {"Abbreviation": "BBB", "TeamName": "Two", "TeamColour": "FE0101"},
    ])
    first, second = styling.resolve_driver_colors(session, "AAA", "BBB")
    assert styling.colour_distance(first, second) >= config.SAME_COLOUR_DISTANCE


def test_missing_colours_fall_back_to_defaults_and_fastf1_spelling_works():
    assert styling.resolve_driver_colors(FakeSession(), "VER", "NOR") == config.DRIVER_COLORS
    session = _session_with([
        {"Abbreviation": "VER", "TeamName": "RB", "TeamColor": "3671C6"},
        {"Abbreviation": "LEC", "TeamName": "FER", "TeamColor": "E8002D"},
    ])
    assert styling.resolve_driver_colors(session, "VER", "LEC")[0] == "#3671C6"
    assert styling.team_name(session, "LEC") == "FER"
    assert styling.team_name(FakeSession(), "XXX") == ""


# --------------------------------------------------------------------------- #
# HTML snippets
# --------------------------------------------------------------------------- #
def test_hero_has_five_lights_and_escapes_text():
    html = ui.hero_html("F1 <b>Lab</b>", "Lights & go")
    assert html.count('class="light l') == 5
    assert "&lt;b&gt;" in html and "<b>Lab</b>" not in html
    assert "Lights &amp; go" in html


def test_css_defines_every_light_delay():
    css = ui.global_css()
    for i in range(5):
        assert f".lights .l{i}" in css
    assert config.THEME_ACCENT in css and config.FONT_MONO in css


def test_driver_card_shows_team_edge_and_skips_missing_stats():
    html = ui.driver_card_html("ALP", "#00C2FF", full_name="Alpha <script>", fastest_s=87.589, laps=4)
    assert "--team:#00C2FF" in html and "1:27.589" in html and "Valid laps" in html
    assert "Theoretical best" not in html
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_timing_row_uses_status_colours():
    cells = [
        {"sector": "S1", "seconds": 25.4, "status": "purple"},
        {"sector": "S2", "seconds": 35.9, "status": "green"},
        {"sector": "S3", "seconds": None, "status": "none"},
    ]
    html = ui.timing_row_html("ALP", "#00C2FF", cells)
    assert f"--status:{config.TIMING_PURPLE}" in html
    assert f"--status:{config.TIMING_GREEN}" in html
    assert "25.400" in html and ">-<" in html


def test_stint_strip_and_footer():
    html = ui.stint_strip_html(
        "ALP", "#00C2FF",
        [{"Compound": "SOFT", "Laps": 11, "FirstLap": 1, "LastLap": 11},
         {"Compound": "HARD", "Laps": 11, "FirstLap": 14, "LastLap": 24}],
    )
    assert ">S<" in html and ">H<" in html and "11 laps" in html
    assert f"--tyre:{config.TYRE_COLOURS['SOFT']}" in html
    assert ui.footer_html("", "x") == ""
    assert "Built by <b>Ada</b>" in ui.footer_html("Ada", "Engineer")


# --------------------------------------------------------------------------- #
# Stints
# --------------------------------------------------------------------------- #
def test_stint_summary_single_stint_with_trend(laps_frame):
    valid = la.get_valid_laps(laps_frame, "VER")
    stints = la.stint_summary(valid)
    assert len(stints) == 1
    row = stints.iloc[0]
    assert (row["Compound"], row["Laps"], row["FirstLap"], row["LastLap"]) == ("SOFT", 4, 2, 6)
    assert row["Best_s"] == pytest.approx(90.2)
    assert row["Avg_s"] == pytest.approx(90.45)
    assert row["TrendSPerLap"] == pytest.approx(np.polyfit([2, 3, 4, 6], [90.5, 90.2, 90.8, 90.3], 1)[0])


def test_stint_summary_splits_stints_and_skips_trend_for_short_ones():
    laps = pd.DataFrame({
        "LapNumber": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "LapTimeSeconds": [90.0, 90.2, 90.4, 90.6, 89.0, 89.1, 89.2],
        "Compound": ["soft"] * 4 + ["HARD"] * 3,
        "Stint": [1.0] * 4 + [2.0] * 3,
    })
    stints = la.stint_summary(laps)
    assert stints["Compound"].tolist() == ["SOFT", "HARD"]
    assert stints.loc[0, "TrendSPerLap"] == pytest.approx(0.2)
    assert np.isnan(stints.loc[1, "TrendSPerLap"])  # 3 laps < MIN_STINT_LAPS_FOR_TREND


def test_stint_summary_without_compound_is_empty():
    assert la.stint_summary(pd.DataFrame({"LapNumber": [1.0], "LapTimeSeconds": [90.0]})).empty


# --------------------------------------------------------------------------- #
# Timing-screen sector colours
# --------------------------------------------------------------------------- #
def test_session_best_sectors_across_all_drivers(laps_frame):
    best = sa.session_best_sectors(laps_frame)
    per_driver = [
        la.get_valid_laps(laps_frame, d)["Sector1Seconds"].min() for d in ("VER", "NOR", "LEC")
    ]
    assert best["S1"] == pytest.approx(min(per_driver))
    assert set(best) == {"S1", "S2", "S3"}


def test_sector_timing_cells_purple_green_yellow():
    valid = pd.DataFrame({
        "LapNumber": [1.0, 2.0],
        "LapTimeSeconds": [90.0, 91.0],
        "Sector1Seconds": [30.0, 29.5],   # fastest lap (lap 1) has S1 30.0: slower than personal best 29.5
        "Sector2Seconds": [30.0, 31.0],   # equals personal best, but not the field's best
        "Sector3Seconds": [30.0, 30.5],   # equals the field's best
    })
    cells = sa.sector_timing_cells(valid, {"S1": 29.0, "S2": 29.5, "S3": 30.0})
    assert [c["status"] for c in cells] == ["yellow", "green", "purple"]
    assert cells[0]["personal_best"] == 29.5


def test_sector_timing_cells_handles_missing_data():
    assert sa.sector_timing_cells(pd.DataFrame(columns=["LapTimeSeconds"]), {}) == []
    valid = pd.DataFrame({"LapNumber": [1.0], "LapTimeSeconds": [90.0], "Sector1Seconds": [np.nan],
                          "Sector2Seconds": [30.0], "Sector3Seconds": [30.0]})
    assert sa.sector_timing_cells(valid, {"S1": 29.0, "S2": 30.0, "S3": 30.0})[0]["status"] == "none"


# --------------------------------------------------------------------------- #
# Corners
# --------------------------------------------------------------------------- #
def make_trace(apexes=(1000, 2500, 4000), speeds=(80, 100, 90), brake_zone=150, length=5000):
    """A straight-line-and-V-dips lap: 300 km/h with a V-shaped dip at each apex."""
    d = np.arange(0.0, length + 1, 10.0)
    speed = np.full_like(d, 300.0)
    brake = np.zeros_like(d)
    throttle = np.full_like(d, 100.0)
    for apex, v in zip(apexes, speeds):
        dip = np.clip(1 - np.abs(d - apex) / 250.0, 0, 1)
        speed = np.minimum(speed, 300.0 - dip * (300.0 - v))
        brake[(d >= apex - brake_zone) & (d < apex)] = 1.0
        throttle[(d >= apex - brake_zone) & (d < apex + 100)] = 0.0
    return pd.DataFrame({"Distance": d, "Speed": speed, "Throttle": throttle, "Brake": brake})


def test_detect_corners_finds_apex_brake_point_and_throttle_pickup():
    corners = ta.detect_corners(make_trace())
    assert corners["Corner"].tolist() == [1, 2, 3]
    assert corners["Distance_m"].tolist() == pytest.approx([1000, 2500, 4000], abs=10)
    assert corners["ApexSpeed"].tolist() == pytest.approx([80, 100, 90], abs=1)
    assert corners["BrakeDistance_m"].tolist() == pytest.approx([850, 2350, 3850], abs=10)
    assert corners["FullThrottleDistance_m"].tolist() == pytest.approx([1100, 2600, 4100], abs=10)


def test_shallow_dips_are_not_corners():
    trace = make_trace(apexes=(1000, 3250), speeds=(80, 285))  # second dip loses only 15 km/h
    assert ta.detect_corners(trace)["Corner"].tolist() == [1]


def test_close_minima_merge_into_one_corner_keeping_the_slower_apex():
    trace = make_trace(apexes=(1000, 1080), speeds=(90, 70))
    corners = ta.detect_corners(trace)
    assert len(corners) == 1 and corners.loc[0, "ApexSpeed"] == pytest.approx(70, abs=3)


def test_detect_corners_without_brake_channel_or_data():
    trace = make_trace().drop(columns=["Brake"])
    assert ta.detect_corners(trace)["BrakeDistance_m"].isna().all()
    assert ta.detect_corners(pd.DataFrame()).empty
    assert ta.detect_corners(pd.DataFrame({"Distance": [0.0], "Speed": [1.0]})).empty


def _comparison(a, b):
    return ta.TelemetryComparison("AAA", "BBB", 1, 1, 90.0, 90.0, a, b, pd.DataFrame(), {}, {})


def test_corner_comparison_apex_brake_and_throttle():
    a = make_trace(speeds=(80, 100, 90), brake_zone=150)
    b = make_trace(speeds=(75, 100, 95), brake_zone=170)  # B: slower C1 apex, earlier braking
    table = ta.corner_comparison(_comparison(a, b))
    assert table["ApexDelta"].tolist() == pytest.approx([5, 0, -5], abs=1.5)
    assert table.loc[0, "BrakeLater"] == "AAA"  # shorter braking zone before the apex
    assert table.loc[0, "EarlierOnThrottle"] == "-"
    assert table.loc[1, "Corner"] == 2


def test_corner_comparison_marks_unmatched_corners_as_nan():
    a = make_trace()
    b = make_trace(apexes=(1000,), speeds=(80,))
    table = ta.corner_comparison(_comparison(a, b))
    assert len(table) == 3
    assert table["ApexB"].isna().tolist() == [False, True, True]
    assert table.loc[1, "BrakeLater"] == "-"


# --------------------------------------------------------------------------- #
# Mini-sector dominance
# --------------------------------------------------------------------------- #
def test_assign_segments_makes_equal_bins():
    ids = ta.assign_segments(pd.Series(np.linspace(0, 100, 101)), 4)
    assert sorted(set(ids)) == [0, 1, 2, 3]
    assert np.bincount(ids).tolist() == pytest.approx([25, 25, 25, 26], abs=1)


def test_mini_sector_dominance_winners():
    d = np.linspace(0, 400, 401)
    delta = np.where(d < 200, 5.0, -5.0)
    delta[(d >= 100) & (d < 105)] = 0.0  # too few samples to flip a whole bin
    aligned = pd.DataFrame({"Distance": d, "Speed_Delta": delta})
    table = ta.mini_sector_dominance(aligned, "AAA", "BBB", segments=4)
    assert table["Faster"].tolist() == ["AAA", "AAA", "BBB", "BBB"]
    assert table["MeanSpeedDelta"].iloc[0] == pytest.approx(5.0, abs=0.3)
    assert table["StartDistance_m"].iloc[0] == 0.0


def test_mini_sector_dominance_tie_and_empty():
    d = np.linspace(0, 100, 51)
    table = ta.mini_sector_dominance(pd.DataFrame({"Distance": d, "Speed_Delta": 0.0}), "A", "B", segments=2)
    assert table["Faster"].tolist() == ["Tie", "Tie"]
    assert ta.mini_sector_dominance(pd.DataFrame(), "A", "B").empty


def test_telemetry_summary_mentions_dominance_and_corners():
    session = dl.load_session(2024, 1, "Qualifying", source="demo")
    comparison = ta.build_telemetry_comparison(session.laps, "ALP", "BET")
    text = "\n".join(ta.summarise_telemetry_comparison(comparison))
    assert "Mini-sector dominance" in text
    assert "apex-speed advantage" in text


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
@pytest.fixture
def demo_comparison():
    session = dl.load_session(2024, 1, "Qualifying", source="demo")
    return session, ta.build_telemetry_comparison(session.laps, "ALP", "BET")


def test_track_dominance_plot(demo_comparison, tmp_path):
    session, comparison = demo_comparison
    fig = viz.plot_track_dominance(
        comparison.aligned, "ALP", "BET", colors=("#00C2FF", "#FF3D71"), output_dir=tmp_path
    )
    ax = fig.axes[0]
    assert isinstance(fig, Figure)
    assert "Track Dominance" in ax.get_title(loc="left")
    assert ax.get_xlabel() and ax.get_ylabel() and ax.get_legend() is not None
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["ALP faster", "BET faster", "Level"]
    assert len(ax.collections) >= 2
    assert len(list(tmp_path.glob("*track_dominance.png"))) == 1


def test_track_map_needs_position_data(demo_comparison):
    _, comparison = demo_comparison
    without = comparison.aligned.drop(columns=["X", "Y"])
    assert viz.has_track_position(comparison.aligned) and not viz.has_track_position(without)
    with pytest.raises(ValueError, match="no track position data"):
        viz.plot_track_dominance(without, "ALP", "BET", save=False)


def test_lap_plot_keeps_driver_legend_first_and_adds_tyre_legend(laps_frame):
    a = la.lap_progression(la.get_valid_laps(laps_frame, "VER"))
    b = la.lap_progression(la.get_valid_laps(laps_frame, "NOR"))
    fig = viz.plot_lap_times(a, b, "VER", "NOR", colors=("#3671C6", "#FF8000"), save=False)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["VER", "NOR"]
    tyre_legends = [c for c in ax.get_children() if c.__class__.__name__ == "Legend" and c is not ax.get_legend()]
    assert tyre_legends and [t.get_text() for t in tyre_legends[0].get_texts()] == ["Soft"]
    assert [line.get_color() for line in ax.lines] == ["#3671C6", "#FF8000"]


def test_custom_colours_reach_telemetry_lines(demo_comparison):
    _, comparison = demo_comparison
    fig = viz.plot_telemetry_channel(
        comparison.telemetry_a, comparison.telemetry_b, "ALP", "BET", "Speed",
        colors=("#00C2FF", "#FF3D71"), save=False,
    )
    assert [line.get_color() for line in fig.axes[0].lines] == ["#00C2FF", "#FF3D71"]


def test_corner_markers_are_optional(demo_comparison):
    _, comparison = demo_comparison
    corners = ta.detect_corners(comparison.telemetry_a)
    plain = viz.plot_telemetry_channel(comparison.telemetry_a, comparison.telemetry_b, "ALP", "BET", "Speed", save=False)
    marked = viz.plot_telemetry_channel(
        comparison.telemetry_a, comparison.telemetry_b, "ALP", "BET", "Speed", corners=corners, save=False
    )
    assert len(marked.axes[0].lines) == len(plain.axes[0].lines) + len(corners)
    assert any(t.get_text().strip() == "C1" for t in marked.axes[0].texts)


def test_plots_use_the_dark_theme(laps_frame):
    a = la.lap_progression(la.get_valid_laps(laps_frame, "VER"))
    fig = viz.plot_lap_times(a, a, "VER", "NOR", save=False)
    assert fig.get_facecolor()[:3] == pytest.approx(
        tuple(int(config.THEME_BACKGROUND[i:i + 2], 16) / 255 for i in (1, 3, 5)), abs=0.01
    )
