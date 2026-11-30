"""Unit tests for src.lap_analysis (offline, synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import lap_analysis as la


def _lap_numbers(frame: pd.DataFrame) -> list:
    return [int(n) for n in frame["LapNumber"]]


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "seconds, expected",
    [(83.456, "1:23.456"), (5.0, "0:05.000"), (59.9996, "1:00.000"), (125.5, "2:05.500")],
)
def test_format_lap_time(seconds, expected):
    assert la.format_lap_time(seconds) == expected


@pytest.mark.parametrize("missing", [None, float("nan"), np.nan])
def test_format_lap_time_missing(missing):
    assert la.format_lap_time(missing) == "N/A"


def test_format_delta_is_signed():
    assert la.format_delta(0.1234) == "+0.123 s"
    assert la.format_delta(-0.5) == "-0.500 s"
    assert la.format_delta(None) == "N/A"


@pytest.mark.parametrize(
    "delta, expected",
    [(-0.1, "AAA"), (0.1, "BBB"), (0.0, "Tie"), (0.0004, "Tie"), (float("nan"), "N/A"), (None, "N/A")],
)
def test_faster_label(delta, expected):
    assert la.faster_label(delta, "AAA", "BBB") == expected


# --------------------------------------------------------------------------- #
# Valid lap extraction
# --------------------------------------------------------------------------- #
def test_valid_laps_exclude_deleted_pit_and_untimed(laps_frame):
    valid = la.get_valid_laps(laps_frame, "VER")
    assert _lap_numbers(valid) == [2, 3, 4, 6]
    assert 89.9 not in valid["LapTimeSeconds"].tolist()  # deleted lap


def test_none_in_deleted_column_is_not_treated_as_deleted(laps_frame):
    valid = la.get_valid_laps(laps_frame, "NOR")
    assert _lap_numbers(valid) == [2, 3, 4, 5, 6, 8]


def test_pit_laps_can_be_included(laps_frame):
    valid = la.get_valid_laps(laps_frame, "VER", exclude_pit_laps=False)
    assert _lap_numbers(valid) == [1, 2, 3, 4, 6, 7]


def test_accurate_only_filter(laps_frame):
    valid = la.get_valid_laps(laps_frame, "VER", accurate_only=True)
    assert _lap_numbers(valid) == [2, 3, 6]


def test_quick_laps_only_applies_threshold():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA"] * 3,
            "LapNumber": [1.0, 2.0, 3.0],
            "LapTime": pd.to_timedelta([60.0, 61.0, 70.0], unit="s"),
        }
    )
    valid = la.get_valid_laps(laps, "AAA", quick_laps_only=True)
    assert _lap_numbers(valid) == [1, 2]  # 70 s > 60 s * 1.07


def test_unknown_driver_returns_empty_frame(laps_frame):
    assert la.get_valid_laps(laps_frame, "XXX").empty


def test_missing_required_columns_raise_value_error():
    with pytest.raises(ValueError, match="missing required column"):
        la.get_valid_laps(pd.DataFrame({"Driver": ["AAA"]}), "AAA")


def test_seconds_columns_are_added(laps_frame):
    valid = la.get_valid_laps(laps_frame, "VER")
    assert valid["LapTimeSeconds"].iloc[0] == pytest.approx(90.5)
    sector_total = valid[["Sector1Seconds", "Sector2Seconds", "Sector3Seconds"]].sum(axis=1)
    assert sector_total.iloc[0] == pytest.approx(90.5, abs=1e-3)


def test_missing_sector_columns_become_nan():
    laps = pd.DataFrame(
        {
            "Driver": ["AAA"],
            "LapNumber": [1.0],
            "LapTime": pd.to_timedelta([60.0], unit="s"),
        }
    )
    valid = la.get_valid_laps(laps, "AAA")
    assert valid["Sector1Seconds"].isna().all()


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_compute_lap_stats_values(laps_frame):
    stats = la.compute_lap_stats(la.get_valid_laps(laps_frame, "VER"), "VER")
    assert stats.driver == "VER"
    assert stats.lap_count == 4
    assert stats.fastest_s == pytest.approx(90.2)
    assert stats.fastest_lap_number == 3
    assert stats.slowest_s == pytest.approx(90.8)
    assert stats.slowest_lap_number == 4
    assert stats.average_s == pytest.approx(90.45)
    assert stats.median_s == pytest.approx(90.4)
    assert stats.std_s == pytest.approx(np.std([90.5, 90.2, 90.8, 90.3], ddof=1))


def test_compute_lap_stats_single_lap_has_nan_std():
    valid = pd.DataFrame({"LapNumber": [1.0], "LapTimeSeconds": [60.0]})
    assert np.isnan(la.compute_lap_stats(valid, "AAA").std_s)


def test_compute_lap_stats_empty_raises_actionable_error():
    empty = pd.DataFrame({"LapNumber": [], "LapTimeSeconds": []})
    with pytest.raises(la.NoValidLapsError, match="no valid timed laps"):
        la.compute_lap_stats(empty, "AAA")


def test_lap_stats_table_numeric_and_formatted(laps_frame):
    stats = [
        la.compute_lap_stats(la.get_valid_laps(laps_frame, d), d) for d in ("VER", "NOR")
    ]
    numeric = la.lap_stats_table(stats)
    assert list(numeric["Driver"]) == ["VER", "NOR"]
    assert numeric.loc[1, "Fastest_s"] == pytest.approx(90.0)

    shown = la.lap_stats_table(stats, formatted=True)
    assert shown.loc[0, "Fastest"] == "1:30.200"
    assert shown.loc[1, "Fastest lap #"] == 6


def test_lap_progression_columns_and_int_laps(laps_frame):
    progression = la.lap_progression(la.get_valid_laps(laps_frame, "VER"))
    assert {"LapNumber", "LapTimeSeconds", "Compound"} <= set(progression.columns)
    assert progression["LapNumber"].dtype.kind == "i"


# --------------------------------------------------------------------------- #
# Deltas and summary
# --------------------------------------------------------------------------- #
def test_compute_lap_deltas_uses_common_laps_only(laps_frame):
    a = la.get_valid_laps(laps_frame, "VER")
    b = la.get_valid_laps(laps_frame, "NOR")
    deltas = la.compute_lap_deltas(a, b, "VER", "NOR")
    assert _lap_numbers(deltas) == [2, 3, 4, 6]
    assert deltas["Delta"].tolist() == pytest.approx([-0.1, 0.1, 0.1, 0.3])
    assert deltas["Faster"].tolist() == ["VER", "NOR", "NOR", "NOR"]


def test_compute_lap_deltas_without_overlap_is_empty():
    a = pd.DataFrame({"LapNumber": [1.0], "LapTimeSeconds": [60.0]})
    b = pd.DataFrame({"LapNumber": [2.0], "LapTimeSeconds": [61.0]})
    deltas = la.compute_lap_deltas(a, b, "AAA", "BBB")
    assert deltas.empty
    assert {"LapNumber", "LapTimeA", "LapTimeB", "Delta", "Faster"} <= set(deltas.columns)


def test_summary_describes_fastest_average_and_lap_wins(laps_frame):
    a = la.get_valid_laps(laps_frame, "VER")
    b = la.get_valid_laps(laps_frame, "NOR")
    deltas = la.compute_lap_deltas(a, b, "VER", "NOR")
    lines = la.summarise_lap_comparison(
        la.compute_lap_stats(a, "VER"), la.compute_lap_stats(b, "NOR"), deltas
    )
    text = "\n".join(lines)
    assert "Fastest lap: NOR is quicker by 0.200 s" in text
    assert "Over 4 comparable laps, VER was faster on 1, NOR on 3" in text
    assert "+0.100 s" in text
    assert "Consistency" in text


def test_summary_without_common_laps_explains_why():
    a = pd.DataFrame({"LapNumber": [1.0, 2.0], "LapTimeSeconds": [60.0, 61.0]})
    b = pd.DataFrame({"LapNumber": [3.0, 4.0], "LapTimeSeconds": [62.0, 63.0]})
    deltas = la.compute_lap_deltas(a, b, "AAA", "BBB")
    lines = la.summarise_lap_comparison(
        la.compute_lap_stats(a, "AAA"), la.compute_lap_stats(b, "BBB"), deltas
    )
    assert any("not possible" in line for line in lines)
