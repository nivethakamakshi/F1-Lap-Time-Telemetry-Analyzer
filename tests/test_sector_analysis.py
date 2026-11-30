"""Unit tests for src.sector_analysis (offline, hand-computed expectations)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import sector_analysis as sa
from src.lap_analysis import get_valid_laps

A, B = "AAA", "BBB"


def _valid(s1, s2, s3) -> pd.DataFrame:
    """Build a valid-laps frame (laps 1..n) from three lists of sector seconds."""
    return pd.DataFrame(
        {
            "LapNumber": np.arange(1, len(s1) + 1, dtype=float),
            "LapTimeSeconds": np.array(s1) + np.array(s2) + np.array(s3),
            "Sector1Seconds": s1,
            "Sector2Seconds": s2,
            "Sector3Seconds": s3,
        }
    )


@pytest.fixture
def frames():
    a = _valid([28.0, 27.5, 27.8], [35.0, 35.2, 34.9], [27.0, 27.3, 27.1])
    b = _valid([28.2, 27.4, 27.8], [34.8, 35.3, 35.0], [27.1, 27.2, 27.1])
    return a, b


def test_per_lap_deltas_and_advantages(frames):
    per_lap = sa.compare_sectors_by_lap(*frames, A, B)
    assert per_lap["LapNumber"].tolist() == [1, 2, 3]
    assert per_lap["S1_Delta"].tolist() == pytest.approx([-0.2, 0.1, 0.0])
    assert per_lap["S1_Faster"].tolist() == [A, B, "Tie"]
    assert per_lap["S2_Faster"].tolist() == [B, A, A]
    assert per_lap["S3_Faster"].tolist() == [A, B, "Tie"]


def test_per_lap_uses_only_common_laps(frames):
    a, b = frames
    per_lap = sa.compare_sectors_by_lap(a, b[b["LapNumber"] != 3], A, B)
    assert per_lap["LapNumber"].tolist() == [1, 2]


def test_missing_sector_time_gives_na_advantage(frames):
    a, b = frames
    b = b.copy()
    b.loc[0, "Sector2Seconds"] = np.nan
    per_lap = sa.compare_sectors_by_lap(a, b, A, B)
    assert per_lap.loc[0, "S2_Faster"] == "N/A"
    assert np.isnan(per_lap.loc[0, "S2_Delta"])
    assert per_lap.loc[0, "S1_Faster"] == A  # other sectors unaffected


def test_overall_summary_best_and_average(frames):
    per_lap = sa.compare_sectors_by_lap(*frames, A, B)
    summary = sa.overall_sector_summary(*frames, A, B, per_lap)
    s1, s2, s3 = (summary.iloc[i] for i in range(3))

    assert (s1["Best_A"], s1["Best_B"]) == pytest.approx((27.5, 27.4))
    assert s1["Best_Delta"] == pytest.approx(0.1)
    assert s1["Best_Advantage"] == B
    assert s1["Avg_A"] == pytest.approx((28.0 + 27.5 + 27.8) / 3)
    assert s1["Avg_Advantage"] == A
    assert (s1["LapsFaster_A"], s1["LapsFaster_B"], s1["LapsTied"]) == (1, 1, 1)

    assert s2["Best_Advantage"] == B
    assert s2["Avg_Advantage"] == "Tie"
    assert s3["Best_Advantage"] == A


def test_summary_builds_per_lap_when_not_supplied(frames):
    explicit = sa.overall_sector_summary(
        *frames, A, B, sa.compare_sectors_by_lap(*frames, A, B)
    )
    implicit = sa.overall_sector_summary(*frames, A, B)
    pd.testing.assert_frame_equal(explicit, implicit)


def test_overall_advantage_counts(frames):
    summary = sa.overall_sector_summary(*frames, A, B)
    assert sa.overall_advantage(summary, A, B, "Best") == {A: 1, B: 2, "Tie": 0}
    assert sa.overall_advantage(summary, A, B, "Avg") == {A: 1, B: 0, "Tie": 2}


def test_overall_advantage_rejects_unknown_metric(frames):
    summary = sa.overall_sector_summary(*frames, A, B)
    with pytest.raises(ValueError, match="Unknown sector metric"):
        sa.overall_advantage(summary, A, B, "Median")


def test_theoretical_best_lap(frames):
    a, b = frames
    assert sa.theoretical_best_lap(a) == pytest.approx(27.5 + 34.9 + 27.0)
    assert sa.theoretical_best_lap(b) == pytest.approx(27.4 + 34.8 + 27.1)


def test_theoretical_best_lap_is_nan_if_a_sector_is_missing(frames):
    a, _ = frames
    broken = a.assign(Sector3Seconds=np.nan)
    assert np.isnan(sa.theoretical_best_lap(broken))


def test_no_sector_data_raises_descriptive_error():
    empty = _valid([np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan])
    assert not sa.has_sector_data(empty)
    with pytest.raises(sa.NoSectorDataError, match="No sector times"):
        sa.overall_sector_summary(empty, empty, A, B)


def test_has_sector_data_true_when_any_sector_present(frames):
    assert sa.has_sector_data(frames[0])


def test_summary_text_names_leader_and_theoretical_best(frames):
    a, b = frames
    summary = sa.overall_sector_summary(a, b, A, B)
    lines = sa.summarise_sector_comparison(
        summary, A, B, sa.theoretical_best_lap(a), sa.theoretical_best_lap(b)
    )
    text = "\n".join(lines)
    assert "S1: BBB holds the best sector time, by 0.100 s" in text
    assert "S3: AAA holds the best sector time" in text
    assert "Overall: BBB has the best time in 2 of 3 sectors." in text
    assert "BBB is quicker by 0.100 s" in text


def test_summary_text_reports_even_split():
    a = _valid([27.0], [35.0], [27.0])
    b = _valid([27.0], [35.0], [27.0])
    summary = sa.overall_sector_summary(a, b, A, B)
    text = "\n".join(sa.summarise_sector_comparison(summary, A, B))
    assert "split evenly" in text


def test_works_on_fake_session_laps(laps_frame):
    """Integration with get_valid_laps: NOR's S1 is 0.05 s slower by construction."""
    a = get_valid_laps(laps_frame, "VER")
    b = get_valid_laps(laps_frame, "NOR")
    per_lap = sa.compare_sectors_by_lap(a, b, "VER", "NOR")
    assert per_lap["LapNumber"].tolist() == [2, 3, 4, 6]
    assert sa.has_sector_data(a) and sa.has_sector_data(b)
    summary = sa.overall_sector_summary(a, b, "VER", "NOR", per_lap)
    assert len(summary) == 3
