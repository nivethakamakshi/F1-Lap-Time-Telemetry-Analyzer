"""Unit tests for src.telemetry_analysis (offline, fake car data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import telemetry_analysis as ta
from src.lap_analysis import NoValidLapsError
from tests.fakes import FakeLap, make_car_frame, make_laps_frame


# --------------------------------------------------------------------------- #
# validate_telemetry / missing_channels
# --------------------------------------------------------------------------- #
def test_validate_telemetry_converts_brake_and_sorts():
    raw = pd.DataFrame(
        {
            "Distance": [20.0, 0.0, 10.0],
            "Speed": [120.0, 100.0, 110.0],
            "Brake": [True, False, True],
            "Extra": [1, 2, 3],
        }
    )
    clean = ta.validate_telemetry(raw)
    assert clean["Distance"].tolist() == [0.0, 10.0, 20.0]
    assert clean["Speed"].tolist() == [100.0, 110.0, 120.0]
    assert clean["Brake"].tolist() == [0.0, 1.0, 1.0]  # bool -> float, re-ordered with Distance
    assert clean["Brake"].dtype == "float64"
    assert "Extra" not in clean.columns


def test_validate_telemetry_drops_rows_without_distance_but_does_not_fill():
    raw = pd.DataFrame(
        {"Distance": [0.0, np.nan, 20.0], "Speed": [100.0, 110.0, np.nan]}
    )
    clean = ta.validate_telemetry(raw)
    assert clean["Distance"].tolist() == [0.0, 20.0]
    assert np.isnan(clean["Speed"].iloc[1])  # missing value stays missing


@pytest.mark.parametrize("bad", [None, pd.DataFrame()])
def test_validate_telemetry_rejects_empty(bad):
    with pytest.raises(ta.TelemetryUnavailableError, match="empty"):
        ta.validate_telemetry(bad)


def test_validate_telemetry_requires_distance_and_speed():
    with pytest.raises(ta.TelemetryUnavailableError, match="Speed"):
        ta.validate_telemetry(pd.DataFrame({"Distance": [0.0, 1.0]}))
    with pytest.raises(ta.TelemetryUnavailableError, match="Distance"):
        ta.validate_telemetry(pd.DataFrame({"Speed": [1.0, 2.0]}))


def test_missing_channels_reports_absent_and_all_nan():
    frame = pd.DataFrame(
        {"Distance": [0.0, 1.0], "Speed": [1.0, 2.0], "RPM": [np.nan, np.nan]}
    )
    assert set(ta.missing_channels(frame)) == {"Throttle", "Brake", "RPM", "Gear"}


# --------------------------------------------------------------------------- #
# align_by_distance
# --------------------------------------------------------------------------- #
def test_align_by_distance_matches_nearest_sample_without_interpolation():
    a = pd.DataFrame({"Distance": [0.0, 10.0, 20.0, 30.0], "Speed": [100.0, 110.0, 120.0, 130.0]})
    b = pd.DataFrame({"Distance": [1.0, 21.0, 100.0], "Speed": [200.0, 220.0, 300.0]})

    aligned = ta.align_by_distance(a, b, tolerance_m=5.0)

    # 10 m and 30 m have no B sample within 5 m, so they are dropped (not filled).
    assert aligned["Distance"].tolist() == [0.0, 20.0]
    assert aligned["Speed_A"].tolist() == [100.0, 120.0]
    assert aligned["Speed_B"].tolist() == [200.0, 220.0]
    assert aligned["Speed_Delta"].tolist() == [-100.0, -100.0]
    assert aligned["MatchGap_m"].tolist() == pytest.approx([1.0, 1.0])
    assert set(aligned["Speed_B"]) <= set(b["Speed"])  # only original readings


def test_align_by_distance_returns_empty_when_nothing_is_close():
    a = pd.DataFrame({"Distance": [0.0], "Speed": [100.0]})
    b = pd.DataFrame({"Distance": [500.0], "Speed": [200.0]})
    assert ta.align_by_distance(a, b, tolerance_m=5.0).empty


def test_align_by_distance_keeps_missing_channel_values_missing():
    a = pd.DataFrame({"Distance": [0.0, 10.0], "Speed": [100.0, 110.0], "RPM": [9000.0, 9100.0]})
    b = pd.DataFrame({"Distance": [0.0, 10.0], "Speed": [101.0, 111.0], "RPM": [np.nan, 9200.0]})
    aligned = ta.align_by_distance(a, b, tolerance_m=1.0)
    assert np.isnan(aligned["RPM_B"].iloc[0])
    assert aligned["RPM_B"].iloc[1] == 9200.0


def test_align_by_distance_only_uses_channels_present_in_both():
    a = pd.DataFrame({"Distance": [0.0], "Speed": [100.0], "RPM": [9000.0]})
    b = pd.DataFrame({"Distance": [0.0], "Speed": [101.0]})
    aligned = ta.align_by_distance(a, b)
    assert "RPM_A" not in aligned.columns and "RPM_B" not in aligned.columns


# --------------------------------------------------------------------------- #
# Lap selection and retrieval
# --------------------------------------------------------------------------- #
def test_select_driver_lap_defaults_to_fastest_valid_lap(laps_frame):
    lap = ta.select_driver_lap(laps_frame, "VER")
    assert int(lap["LapNumber"]) == 3  # 90.2 s; the faster 89.9 s lap is deleted


def test_select_driver_lap_by_number_and_missing_number(laps_frame):
    assert int(ta.select_driver_lap(laps_frame, "NOR", 8)["LapNumber"]) == 8
    with pytest.raises(NoValidLapsError, match="no valid lap number 5"):
        ta.select_driver_lap(laps_frame, "VER", 5)  # deleted lap


def test_select_driver_lap_without_valid_laps(laps_frame):
    with pytest.raises(NoValidLapsError):
        ta.select_driver_lap(laps_frame, "XXX")


def test_get_lap_telemetry_returns_validated_frame(laps_frame):
    lap = ta.select_driver_lap(laps_frame, "VER")
    telemetry = ta.get_lap_telemetry(lap)
    assert {"Distance", "Speed", "Throttle", "Brake", "RPM", "nGear"} <= set(telemetry.columns)
    assert telemetry["Distance"].is_monotonic_increasing
    assert telemetry["Brake"].dtype == "float64"


def test_get_lap_telemetry_handles_unavailable_data():
    laps = make_laps_frame(has_telemetry=False)
    lap = ta.select_driver_lap(laps, "VER")
    with pytest.raises(ta.TelemetryUnavailableError, match="No telemetry available"):
        ta.get_lap_telemetry(lap)


def test_get_lap_telemetry_rejects_object_without_car_data():
    with pytest.raises(ta.TelemetryUnavailableError):
        ta.get_lap_telemetry(object())


# --------------------------------------------------------------------------- #
# build_telemetry_comparison
# --------------------------------------------------------------------------- #
def test_build_comparison_uses_each_drivers_fastest_lap(laps_frame):
    comparison = ta.build_telemetry_comparison(laps_frame, "VER", "NOR")
    assert (comparison.lap_number_a, comparison.lap_number_b) == (3, 6)
    assert comparison.lap_time_a_s == pytest.approx(90.2)
    assert comparison.lap_time_b_s == pytest.approx(90.0)
    assert not comparison.aligned.empty
    assert "Speed_Delta" in comparison.aligned.columns


def test_build_comparison_for_specific_lap(laps_frame):
    comparison = ta.build_telemetry_comparison(laps_frame, "VER", "NOR", lap_number=2)
    assert (comparison.lap_number_a, comparison.lap_number_b) == (2, 2)


def test_aligned_values_are_original_samples(laps_frame):
    comparison = ta.build_telemetry_comparison(laps_frame, "VER", "NOR")
    original_b = set(comparison.telemetry_b["Speed"])
    assert set(comparison.aligned["Speed_B"].dropna()) <= original_b


def test_build_comparison_names_driver_when_telemetry_unavailable():
    laps = make_laps_frame(has_telemetry=False)
    with pytest.raises(ta.TelemetryUnavailableError, match="^VER:"):
        ta.build_telemetry_comparison(laps, "VER", "NOR")


def test_build_comparison_propagates_missing_lap(laps_frame):
    with pytest.raises(NoValidLapsError):
        ta.build_telemetry_comparison(laps_frame, "VER", "NOR", lap_number=1)  # out lap


# --------------------------------------------------------------------------- #
# Statistics and summary
# --------------------------------------------------------------------------- #
def test_summary_stats_hand_computed():
    telemetry = pd.DataFrame(
        {
            "Distance": [0.0, 1.0, 2.0],
            "Speed": [100.0, 200.0, 300.0],
            "Throttle": [0.0, 100.0, 100.0],
            "Brake": [1.0, 0.0, 0.0],
            "RPM": [8000.0, 10000.0, 12000.0],
            "nGear": [2.0, 3.0, 3.0],
        }
    )
    stats = ta.telemetry_summary_stats(telemetry)
    assert stats["top_speed_kmh"] == 300.0
    assert stats["min_speed_kmh"] == 100.0
    assert stats["avg_speed_kmh"] == 200.0
    assert stats["full_throttle_pct"] == pytest.approx(200 / 3)
    assert stats["braking_pct"] == pytest.approx(100 / 3)
    assert stats["max_rpm"] == 12000.0
    assert stats["gear_changes"] == 1.0


def test_summary_stats_are_nan_for_absent_channels():
    stats = ta.telemetry_summary_stats(pd.DataFrame({"Distance": [0.0], "Speed": [100.0]}))
    assert stats["top_speed_kmh"] == 100.0
    assert np.isnan(stats["max_rpm"]) and np.isnan(stats["gear_changes"])


def test_summarise_telemetry_comparison_mentions_both_drivers(laps_frame):
    comparison = ta.build_telemetry_comparison(laps_frame, "VER", "NOR")
    text = "\n".join(ta.summarise_telemetry_comparison(comparison))
    assert "VER's lap 3 (1:30.200) with NOR's lap 6 (1:30.000)" in text
    assert "Top speed" in text
    assert "distance-matched samples" in text


def test_fake_lap_is_a_series_with_car_data():
    lap = FakeLap({"LapNumber": 4.0, "Driver": "VER"})
    assert len(lap.get_car_data()) == len(make_car_frame(0))
