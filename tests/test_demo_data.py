"""Tests for the synthetic demo data source (fully offline, deterministic)."""

from __future__ import annotations

import pandas as pd
import pytest

from src import data_loader as dl
from src import demo_data
from src import lap_analysis as la
from src import sector_analysis as sa
from src import telemetry_analysis as ta


@pytest.fixture
def quali():
    return dl.load_session(2024, 1, "Qualifying", source="demo")


@pytest.fixture
def race():
    return dl.load_session(2024, 1, "Race", source="demo")


def test_calendar_and_sessions():
    assert dl.list_grands_prix(2024, "demo") == [(1, demo_data.EVENT_NAME)]
    assert dl.available_session_types(2024, 1, "demo") == ["Qualifying", "Race"]


def test_drivers_are_fictional_and_labelled(quali):
    assert dl.get_available_drivers(quali) == ["ALP", "BET", "CHA", "DEL"]
    assert dl.get_driver_labels(quali)["ALP"] == "ALP - Alpha Driver"
    assert "synthetic" in dl.describe_session(quali)


def test_data_is_deterministic():
    first = demo_data.build_laps("Race")
    second = demo_data.build_laps("Race")
    pd.testing.assert_frame_equal(pd.DataFrame(first), pd.DataFrame(second))


def test_qualifying_filters(quali):
    alp = la.get_valid_laps(quali.laps, "ALP")
    assert [int(n) for n in alp["LapNumber"]] == [2, 3, 6, 7]
    bet = la.get_valid_laps(quali.laps, "BET")
    assert 3 not in [int(n) for n in bet["LapNumber"]]  # the deleted lap
    assert 3 in [int(n) for n in la.get_valid_laps(quali.laps, "ALP")["LapNumber"]]


def test_race_has_one_pit_stop_and_tyre_change(race):
    valid = la.get_valid_laps(race.laps, "ALP")
    assert len(valid) == demo_data.RACE_LAPS - 2  # only the in-lap and out-lap are removed
    all_laps = la.get_valid_laps(race.laps, "ALP", exclude_pit_laps=False)
    compounds = all_laps.sort_values("LapNumber")["Compound"].unique().tolist()
    assert compounds == ["SOFT", "HARD"]


def test_pace_order_follows_driver_offsets(quali):
    fastest = {
        d: la.compute_lap_stats(la.get_valid_laps(quali.laps, d), d).fastest_s
        for d in ("ALP", "CHA", "DEL")
    }
    assert fastest["ALP"] < fastest["CHA"] < fastest["DEL"]


def test_sectors_sum_to_lap_time(quali):
    valid = la.get_valid_laps(quali.laps, "ALP")
    total = valid[["Sector1Seconds", "Sector2Seconds", "Sector3Seconds"]].sum(axis=1)
    assert total.tolist() == pytest.approx(valid["LapTimeSeconds"].tolist(), abs=2e-3)
    a, b = (la.get_valid_laps(quali.laps, d) for d in ("ALP", "BET"))
    assert len(sa.overall_sector_summary(a, b, "ALP", "BET")) == 3


def test_telemetry_is_realistic(quali):
    comparison = ta.build_telemetry_comparison(quali.laps, "ALP", "BET")
    tel = comparison.telemetry_a
    assert 4000 < tel["Distance"].iloc[-1] < 6500  # a plausible lap length in metres
    assert 280 < tel["Speed"].max() <= 335
    assert tel["nGear"].between(1, 8).all()
    assert tel["Throttle"].between(0, 100).all()
    assert tel["RPM"].between(7000, 13000).all()
    assert 0 < tel["Brake"].mean() < 0.5
    assert not comparison.aligned.empty


def test_unknown_demo_session_is_rejected():
    with pytest.raises(dl.SessionLoadError, match="only has these sessions"):
        demo_data.load_session("Sprint")
