"""Tests for src.openf1_loader using an offline fake of the OpenF1 API."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import config
from src import data_loader as dl
from src import lap_analysis as la
from src import openf1_loader as of
from src import sector_analysis as sa
from src import telemetry_analysis as ta
from tests import fake_openf1 as fake


@pytest.fixture(autouse=True)
def api(monkeypatch, tmp_path):
    """Route all OpenF1 traffic to the fake and keep the cache and sleeping out of the way."""
    server = fake.FakeOpenF1()
    monkeypatch.setattr(of, "_fetch", server)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "OPENF1_RETRY_BACKOFF_S", 0.0)
    return server


@pytest.fixture
def session():
    return of.load_session(2024, 1, "Qualifying")


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def test_grands_prix_are_chronological_without_testing_or_cancelled():
    assert of.list_grands_prix(2024) == [(1, "Bahrain Grand Prix"), (2, "Saudi Arabian Grand Prix")]


def test_available_sessions_follow_openf1_listing():
    assert of.available_session_types(2024, 1) == ["Practice 1", "Qualifying", "Race"]
    assert of.available_session_types(2024, 2) == ["Qualifying"]


def test_season_before_2023_is_rejected_without_network(api):
    with pytest.raises(dl.SessionLoadError, match="only has data from 2023"):
        of.list_grands_prix(2022)
    assert api.requests == []


def test_empty_season_is_reported():
    with pytest.raises(dl.SessionLoadError, match="no race weekends for 2030"):
        of.list_grands_prix(2030)


def test_unknown_round_is_reported():
    with pytest.raises(dl.SessionLoadError, match="Round 9 does not exist"):
        of.available_session_types(2024, 9)


# --------------------------------------------------------------------------- #
# Session and laps
# --------------------------------------------------------------------------- #
def test_session_metadata(session):
    assert dl.describe_session(session) == "2024 Bahrain Grand Prix - Qualifying"
    assert dl.get_available_drivers(session) == ["LEC", "NOR", "VER"]
    assert dl.get_driver_labels(session)["VER"] == "VER - Max Verstappen"


def test_valid_laps_exclude_in_out_and_untimed_laps(session):
    valid = la.get_valid_laps(session.laps, "VER")
    assert [int(n) for n in valid["LapNumber"]] == [2, 3, 6]
    assert valid["LapTimeSeconds"].tolist() == pytest.approx([90.5, 90.2, 89.9])


def test_in_lap_is_the_lap_before_a_pit_out_lap(session):
    laps = session.laps[session.laps["Driver"] == "VER"].set_index("LapNumber")
    assert laps.loc[4.0, "PitInTime"] is not pd.NaT and pd.notna(laps.loc[4.0, "PitInTime"])
    assert pd.isna(laps.loc[3.0, "PitInTime"])
    assert pd.notna(laps.loc[5.0, "PitOutTime"]) and pd.notna(laps.loc[1.0, "PitOutTime"])


def test_pit_laps_can_be_included(session):
    valid = la.get_valid_laps(session.laps, "NOR", exclude_pit_laps=False)
    assert [int(n) for n in valid["LapNumber"]] == [1, 2, 3, 4, 5, 6]


def test_accurate_flag_is_derived(session):
    valid = la.get_valid_laps(session.laps, "LEC", accurate_only=True)
    assert [int(n) for n in valid["LapNumber"]] == [2, 3, 6]


def test_tyre_information_comes_from_stints(session):
    laps = session.laps[session.laps["Driver"] == "VER"].set_index("LapNumber")
    assert laps.loc[2.0, "Compound"] == "SOFT" and laps.loc[2.0, "TyreLife"] == 2.0
    assert laps.loc[6.0, "Compound"] == "MEDIUM" and laps.loc[6.0, "TyreLife"] == 5.0
    assert laps.loc[6.0, "Stint"] == 2.0


def test_sector_data_flows_into_sector_analysis(session):
    a, b = (la.get_valid_laps(session.laps, d) for d in ("VER", "NOR"))
    summary = sa.overall_sector_summary(a, b, "VER", "NOR")
    assert len(summary) == 3
    assert (summary["Best_Advantage"] == "NOR").all()  # NOR is 0.2 s quicker everywhere


def test_laps_and_rows_keep_their_types(session):
    valid = la.get_valid_laps(session.laps, "VER")
    assert type(valid).__name__ == "Laps"
    assert type(valid.iloc[0]).__name__ == "Lap"


def test_missing_session_lists_alternatives():
    with pytest.raises(dl.SessionLoadError, match=r"no 'Sprint' session.*Practice 1, Qualifying, Race"):
        of.load_session(2024, 1, "Sprint")


def test_session_without_laps_is_reported():
    with pytest.raises(dl.SessionLoadError, match="no lap data"):
        of.load_session(2024, 1, "Race")


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
def test_telemetry_is_requested_per_lap_with_raw_operators(session, api):
    comparison = ta.build_telemetry_comparison(session.laps, "VER", "NOR")
    car_requests = [u for u in api.requests if "/car_data" in u]
    assert len(car_requests) == 2
    assert "&date>=2024-03-01T" in car_requests[0] and "&date<=2024-03-01T" in car_requests[0]
    assert "==" not in car_requests[0]
    assert "+" not in car_requests[0] and "%2B" not in car_requests[0]
    assert (comparison.lap_number_a, comparison.lap_number_b) == (6, 6)


def test_telemetry_has_distance_and_converted_brake(session):
    comparison = ta.build_telemetry_comparison(session.laps, "VER", "NOR")
    tel = comparison.telemetry_a
    assert tel["Distance"].is_monotonic_increasing
    assert tel["Distance"].iloc[-1] == pytest.approx(
        (tel["Speed"].iloc[:-1].to_numpy() / 3.6 * 0.27).sum(), rel=0.1
    )
    assert set(tel["Brake"].unique()) <= {0.0, 1.0}
    assert tel["Brake"].sum() > 0
    assert {"Speed", "Throttle", "RPM", "nGear"} <= set(tel.columns)
    assert not comparison.aligned.empty


def test_position_is_joined_by_nearest_sample_without_interpolation(session, api):
    comparison = ta.build_telemetry_comparison(session.laps, "VER", "NOR")
    tel = comparison.telemetry_a
    assert {"X", "Y"} <= set(tel.columns)
    assert tel[["X", "Y"]].notna().all().all()
    assert api.count("location") == 2
    assert {"X", "Y"} <= set(comparison.aligned.columns)
    raw_x = {int(1000 * np.cos(2 * np.pi * t)) for t in np.linspace(0, 1, 2000)}
    assert set(tel["X"].round().astype(int)) <= raw_x | set(range(-1001, 1002))  # only original readings


def test_missing_position_data_only_disables_the_map(session, api):
    api.with_location = False
    comparison = ta.build_telemetry_comparison(session.laps, "VER", "NOR")
    assert "X" not in comparison.telemetry_a.columns
    assert not comparison.aligned.empty


def test_team_colours_reach_the_results_table(session):
    colours = dict(zip(session.results["Abbreviation"], session.results["TeamColour"]))
    assert colours["VER"] == "3671C6"


def test_lap_without_start_time_has_no_telemetry(session):
    laps = session.laps.copy()
    laps["LapStartDate"] = pd.NaT
    with pytest.raises(ta.TelemetryUnavailableError, match="no start time"):
        ta.build_telemetry_comparison(laps, "VER", "NOR")


def test_no_car_data_gives_graceful_error(session, api):
    api.script(*[(404, json.dumps({"detail": "No results found."}))] * 2)
    with pytest.raises(ta.TelemetryUnavailableError, match="no car data"):
        ta.build_telemetry_comparison(session.laps, "VER", "NOR")


# --------------------------------------------------------------------------- #
# HTTP behaviour
# --------------------------------------------------------------------------- #
def test_rate_limit_is_retried_then_succeeds(api):
    api.script((429, "slow down"), (429, "slow down"))
    assert of.list_grands_prix(2024)[0] == (1, "Bahrain Grand Prix")
    assert api.count("meetings") == 3


def test_persistent_rate_limit_gives_actionable_error(api, monkeypatch):
    api.script(*[(429, "slow down")] * config.OPENF1_MAX_RETRIES)
    with pytest.raises(dl.SessionLoadError, match="rate-limiting.*Wait a minute"):
        of.list_grands_prix(2024)


def test_server_error_is_reported(api):
    api.script(*[(500, "boom")] * config.OPENF1_MAX_RETRIES)
    with pytest.raises(dl.SessionLoadError, match="HTTP 500"):
        of.list_grands_prix(2024)


def test_error_detail_from_api_is_surfaced(api):
    api.script((200, json.dumps({"detail": "Invalid filter"})))
    with pytest.raises(dl.SessionLoadError, match="Invalid filter"):
        of.list_grands_prix(2024)


def test_unreadable_json_is_reported(api):
    api.script((200, "<html>not json</html>"))
    with pytest.raises(dl.SessionLoadError, match="unreadable"):
        of.list_grands_prix(2024)


def test_responses_are_cached_on_disk(api):
    of.list_grands_prix(2024)
    first = len(api.requests)
    of.list_grands_prix(2024)
    assert len(api.requests) == first
    assert list((config.CACHE_DIR / config.OPENF1_CACHE_SUBDIR).glob("*.json"))


def test_empty_results_are_not_cached(api):
    with pytest.raises(dl.SessionLoadError):
        of.list_grands_prix(2030)
    with pytest.raises(dl.SessionLoadError):
        of.list_grands_prix(2030)
    assert api.count("meetings") == 2


def test_network_failure_is_wrapped(monkeypatch):
    def offline(url):
        raise OSError("no route")

    monkeypatch.undo()  # restore the real _fetch (and let it fail on a blocked address)
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("no route")))
    with pytest.raises(dl.SessionLoadError, match="Could not reach OpenF1.*Demo"):
        of._fetch("https://api.openf1.org/v1/meetings?year=2024")


# --------------------------------------------------------------------------- #
# Through data_loader
# --------------------------------------------------------------------------- #
def test_data_loader_dispatches_to_openf1():
    assert dl.list_grands_prix(2024, "openf1")[0] == (1, "Bahrain Grand Prix")
    assert dl.available_session_types(2024, 2, "openf1") == ["Qualifying"]
    loaded = dl.load_session(2024, 1, "Qualifying", source="openf1")
    assert dl.validate_drivers(loaded, ["ver", "nor"]) == ["VER", "NOR"]


def test_openf1_is_the_default_source():
    assert config.DEFAULT_DATA_SOURCE == "openf1"
    assert dl.load_session(2024, 1, "Q").name == "Qualifying"


def test_seasons_follow_the_source():
    assert min(dl.seasons_for("openf1")) == config.OPENF1_FIRST_SEASON
    assert dl.seasons_for("demo") == [config.DEMO_SEASON]
    assert min(dl.seasons_for("fastf1")) == config.FIRST_SUPPORTED_SEASON
    assert np.all(np.diff(dl.seasons_for("openf1")) < 0)  # newest first


def test_unknown_source_is_rejected():
    with pytest.raises(dl.SessionLoadError, match="Unknown data source 'bogus'"):
        dl.resolve_source("bogus")
