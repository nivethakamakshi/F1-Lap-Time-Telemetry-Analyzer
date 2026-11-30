"""Unit tests for src.visualizations: structure of figures and saving behaviour."""

from __future__ import annotations

import pandas as pd
import pytest
from matplotlib.figure import Figure

import config
from src import lap_analysis as la
from src import sector_analysis as sa
from src import telemetry_analysis as ta
from src import visualizations as viz

A, B = "VER", "NOR"


@pytest.fixture
def valid(laps_frame):
    return la.get_valid_laps(laps_frame, A), la.get_valid_laps(laps_frame, B)


@pytest.fixture
def telemetry(laps_frame):
    return ta.build_telemetry_comparison(laps_frame, A, B)


def _assert_decorated(fig: Figure, title_contains: str, xlabel: str, ylabel: str) -> None:
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    assert title_contains in ax.get_title(loc="left")
    assert ax.get_xlabel() == xlabel
    assert ax.get_ylabel() == ylabel
    assert ax.get_legend() is not None


def test_lap_time_plot_has_title_units_legend_and_saves(valid, tmp_path):
    fig = viz.plot_lap_times(
        la.lap_progression(valid[0]),
        la.lap_progression(valid[1]),
        A,
        B,
        session_label="2024 Test GP - Qualifying",
        output_dir=tmp_path,
    )
    _assert_decorated(fig, "Lap Time Progression", "Lap number (-)", "Lap time (s)")
    assert "2024 Test GP - Qualifying" in fig.axes[0].get_title(loc="left")
    assert [t.get_text() for t in fig.axes[0].get_legend().get_texts()] == [A, B]
    saved = list(tmp_path.glob("*.png"))
    assert len(saved) == 1 and "lap_times" in saved[0].name


def test_save_false_writes_nothing(valid, tmp_path):
    viz.plot_lap_times(
        la.lap_progression(valid[0]), la.lap_progression(valid[1]), A, B,
        save=False, output_dir=tmp_path,
    )
    assert list(tmp_path.iterdir()) == []


def test_default_output_directory_is_configurable(valid, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    viz.plot_lap_times(la.lap_progression(valid[0]), la.lap_progression(valid[1]), A, B)
    assert len(list((tmp_path / "plots").glob("*.png"))) == 1


def test_lap_time_plot_with_both_drivers_empty_raises():
    empty = pd.DataFrame({"LapNumber": [], "LapTimeSeconds": []})
    with pytest.raises(ValueError, match="neither driver"):
        viz.plot_lap_times(empty, empty, A, B, save=False)


def test_lap_delta_plot(valid, tmp_path):
    deltas = la.compute_lap_deltas(valid[0], valid[1], A, B)
    fig = viz.plot_lap_delta(deltas, A, B, output_dir=tmp_path)
    _assert_decorated(fig, "Lap Time Delta", "Lap number (-)", f"Delta, {A} - {B} (s)")
    assert len(fig.axes[0].patches) >= len(deltas)


def test_lap_delta_plot_requires_common_laps():
    empty = pd.DataFrame({"LapNumber": [], "Delta": []})
    with pytest.raises(ValueError, match="share no valid lap"):
        viz.plot_lap_delta(empty, A, B, save=False)


@pytest.mark.parametrize("metric, word", [("Best", "Best"), ("Avg", "Average")])
def test_sector_bar_chart(valid, tmp_path, metric, word):
    summary = sa.overall_sector_summary(valid[0], valid[1], A, B)
    fig = viz.plot_sector_comparison(summary, A, B, metric=metric, output_dir=tmp_path)
    _assert_decorated(fig, f"{word} Sector Times", "Sector (-)", "Sector time (s)")
    assert len(fig.axes[0].containers) == 2  # one bar group per driver
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_sector_chart_rejects_bad_metric(valid):
    summary = sa.overall_sector_summary(valid[0], valid[1], A, B)
    with pytest.raises(ValueError, match="metric must be"):
        viz.plot_sector_comparison(summary, A, B, metric="Median", save=False)


@pytest.mark.parametrize("channel", list(config.TELEMETRY_CHANNELS))
def test_each_telemetry_channel_overlay(telemetry, tmp_path, channel):
    spec = config.TELEMETRY_CHANNELS[channel]
    fig = viz.plot_telemetry_channel(
        telemetry.telemetry_a, telemetry.telemetry_b, A, B, channel, output_dir=tmp_path
    )
    _assert_decorated(
        fig, f"{channel} vs Distance", "Distance (m)", f"{spec['label']} ({spec['unit']})"
    )
    assert len(fig.axes[0].lines) == 2
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_unknown_channel_is_rejected(telemetry):
    with pytest.raises(ValueError, match="Unknown telemetry channel"):
        viz.plot_telemetry_channel(
            telemetry.telemetry_a, telemetry.telemetry_b, A, B, "Boost", save=False
        )


def test_plot_all_telemetry_skips_channels_missing_for_both(telemetry, tmp_path):
    a = telemetry.telemetry_a.drop(columns=["RPM"])
    b = telemetry.telemetry_b.drop(columns=["RPM"])
    figures = viz.plot_all_telemetry(a, b, A, B, output_dir=tmp_path)
    assert set(figures) == {"Speed", "Throttle", "Brake", "Gear"}
    assert len(list(tmp_path.glob("*.png"))) == 4


def test_plot_all_telemetry_builds_every_channel(telemetry):
    figures = viz.plot_all_telemetry(
        telemetry.telemetry_a, telemetry.telemetry_b, A, B, save=False
    )
    assert set(figures) == set(config.TELEMETRY_CHANNELS)


def test_speed_delta_plot(telemetry, tmp_path):
    fig = viz.plot_speed_delta(telemetry.aligned, A, B, output_dir=tmp_path)
    _assert_decorated(fig, "Speed Difference", "Distance (m)", "Speed difference (km/h)")


def test_speed_delta_plot_without_alignment_raises():
    with pytest.raises(ValueError, match="no distance-aligned"):
        viz.plot_speed_delta(pd.DataFrame(), A, B, save=False)


def test_filenames_are_sanitised(tmp_path):
    fig = Figure()
    path = viz.save_figure(fig, "2024 Monaco GP / Q: VER vs NOR", tmp_path)
    assert path.parent == tmp_path
    assert path.name == "2024_Monaco_GP_Q_VER_vs_NOR.png"
    assert path.exists()
