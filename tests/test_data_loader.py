"""Unit tests for src.data_loader. FastF1 is fully mocked, so no network is used."""

from __future__ import annotations

import pandas as pd
import pytest

import config
from src import data_loader as dl
from tests.fakes import FakeSession, make_event_schedule, make_laps_frame


@pytest.fixture(autouse=True)
def _fastf1_source_without_real_cache(monkeypatch):
    """These tests exercise the FastF1 path; never touch the real cache directory."""
    monkeypatch.setattr(config, "DEFAULT_DATA_SOURCE", "fastf1")
    monkeypatch.setattr(dl, "enable_cache", lambda *args, **kwargs: None)


# --------------------------------------------------------------------------- #
# Session codes and cache
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "value, code",
    [("Race", "R"), ("q", "Q"), ("Sprint Qualifying", "SQ"), (" fp1 ", "FP1"), ("sprint", "S")],
)
def test_resolve_session_code(value, code):
    assert dl.resolve_session_code(value) == code


@pytest.mark.parametrize("value", ["Warm-up", "", "   ", None])
def test_resolve_session_code_rejects_unknown(value):
    with pytest.raises(dl.SessionLoadError):
        dl.resolve_session_code(value)


def test_enable_cache_creates_directory_and_enables_fastf1(tmp_path, monkeypatch):
    monkeypatch.undo()  # drop the autouse stub so the real function runs
    calls = []
    monkeypatch.setattr(
        dl.fastf1.Cache, "configure", lambda **kwargs: calls.append(kwargs["cache_dir"])
    )
    target = tmp_path / "nested" / "cache"
    assert dl.enable_cache(target) == target
    assert target.is_dir()
    assert calls == [str(target)]


def test_enable_cache_reports_unwritable_location(tmp_path, monkeypatch):
    monkeypatch.undo()
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(dl.SessionLoadError, match="Cannot create the FastF1 cache"):
        dl.enable_cache(blocker / "cache")


# --------------------------------------------------------------------------- #
# Loading sessions
# --------------------------------------------------------------------------- #
def test_load_session_success(monkeypatch):
    session = FakeSession()
    seen = {}

    def fake_get_session(year, round_number, code):
        seen.update(year=year, round=round_number, code=code)
        return session

    monkeypatch.setattr(dl.fastf1, "get_session", fake_get_session)
    result = dl.load_session(2024, 5, "Qualifying")

    assert result is session
    assert seen == {"year": 2024, "round": 5, "code": "Q"}
    assert session.load_kwargs["laps"] is True
    assert session.load_kwargs["telemetry"] is True
    assert session.load_kwargs["weather"] is config.LOAD_WEATHER


def test_load_session_can_skip_telemetry(monkeypatch):
    session = FakeSession()
    monkeypatch.setattr(dl.fastf1, "get_session", lambda *a: session)
    dl.load_session(2024, 1, "Race", load_telemetry=False)
    assert session.load_kwargs["telemetry"] is False


def test_unknown_session_type_fails_before_any_network_call(monkeypatch):
    def boom(*args):
        raise AssertionError("FastF1 must not be called for an invalid session type")

    monkeypatch.setattr(dl.fastf1, "get_session", boom)
    with pytest.raises(dl.SessionLoadError, match="Unknown session type"):
        dl.load_session(2024, 1, "Warm-up")


def test_missing_event_gives_descriptive_error(monkeypatch):
    def fail(*args):
        raise ValueError("Invalid round")

    monkeypatch.setattr(dl.fastf1, "get_session", fail)
    with pytest.raises(dl.SessionLoadError, match="Could not find the session 2024 round 99"):
        dl.load_session(2024, 99, "Race")


def test_load_failure_is_wrapped_with_advice(monkeypatch):
    session = FakeSession(load_error=ConnectionError("timing API unreachable"))
    monkeypatch.setattr(dl.fastf1, "get_session", lambda *a: session)
    with pytest.raises(dl.SessionLoadError, match="timing API unreachable.*Try again later"):
        dl.load_session(2024, 1, "Race")


def test_session_without_laps_is_rejected(monkeypatch):
    session = FakeSession(laps=pd.DataFrame({"Driver": []}))
    monkeypatch.setattr(dl.fastf1, "get_session", lambda *a: session)
    with pytest.raises(dl.SessionLoadError, match="contains no lap data.*F1_USERNAME"):
        dl.load_session(2024, 1, "Race")


def test_unreadable_laps_are_reported(monkeypatch):
    session = FakeSession(laps_error=RuntimeError("DataNotLoadedError"))
    monkeypatch.setattr(dl.fastf1, "get_session", lambda *a: session)
    with pytest.raises(dl.SessionLoadError, match="No lap data is available.*fastf1 auth"):
        dl.load_session(2024, 1, "Race")


# --------------------------------------------------------------------------- #
# Schedule helpers
# --------------------------------------------------------------------------- #
def test_list_grands_prix_skips_testing_and_sorts(monkeypatch):
    monkeypatch.setattr(dl.fastf1, "get_event_schedule", lambda year, **kw: make_event_schedule())
    assert dl.list_grands_prix(2024) == [(1, "Test Grand Prix"), (2, "Sprint Grand Prix")]


def test_unsupported_season_is_rejected_without_network(monkeypatch):
    monkeypatch.setattr(
        dl.fastf1, "get_event_schedule", lambda *a, **k: pytest.fail("network used")
    )
    with pytest.raises(dl.SessionLoadError, match="not supported"):
        dl.get_event_schedule(1999)


def test_schedule_download_failure_is_wrapped(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(dl.fastf1, "get_event_schedule", fail)
    with pytest.raises(dl.SessionLoadError, match="Check your internet connection"):
        dl.get_event_schedule(2024)


def test_empty_schedule_is_rejected(monkeypatch):
    monkeypatch.setattr(dl.fastf1, "get_event_schedule", lambda *a, **k: pd.DataFrame())
    with pytest.raises(dl.SessionLoadError, match="empty event schedule"):
        dl.get_event_schedule(2024)


def test_available_session_types_follow_the_weekend_format(monkeypatch):
    monkeypatch.setattr(dl.fastf1, "get_event_schedule", lambda *a, **k: make_event_schedule())
    assert dl.available_session_types(2024, 1) == [
        "Practice 1", "Practice 2", "Practice 3", "Qualifying", "Race",
    ]
    assert dl.available_session_types(2024, 2) == [
        "Practice 1", "Sprint Qualifying", "Sprint", "Qualifying", "Race",
    ]


def test_available_session_types_falls_back_to_all(monkeypatch):
    schedule = make_event_schedule()
    for column in config.SESSION_NAME_COLUMNS:
        schedule[column] = "Mystery Session"
    monkeypatch.setattr(dl.fastf1, "get_event_schedule", lambda *a, **k: schedule)
    assert dl.available_session_types(2024, 1) == list(config.SESSION_TYPES)


def test_available_session_types_unknown_round(monkeypatch):
    monkeypatch.setattr(dl.fastf1, "get_event_schedule", lambda *a, **k: make_event_schedule())
    with pytest.raises(dl.SessionLoadError, match="Round 42 does not exist"):
        dl.available_session_types(2024, 42)


# --------------------------------------------------------------------------- #
# Drivers
# --------------------------------------------------------------------------- #
def test_available_drivers_are_sorted(loaded_session):
    assert dl.get_available_drivers(loaded_session) == ["LEC", "NOR", "VER"]


def test_validate_drivers_is_case_insensitive_and_keeps_order(loaded_session):
    assert dl.validate_drivers(loaded_session, ["ver", " nor "]) == ["VER", "NOR"]


def test_validate_drivers_lists_available_codes_on_error(loaded_session):
    with pytest.raises(dl.InvalidDriverError, match=r"'HAM'.*Available drivers: LEC, NOR, VER"):
        dl.validate_drivers(loaded_session, ["VER", "HAM"])


def test_validate_drivers_rejects_duplicates(loaded_session):
    with pytest.raises(dl.InvalidDriverError, match="two different drivers"):
        dl.validate_drivers(loaded_session, ["VER", "ver"])


def test_driver_without_laps_is_not_available():
    laps = make_laps_frame()
    session = FakeSession(laps=laps[laps["Driver"] != "LEC"])
    session.load()
    with pytest.raises(dl.InvalidDriverError):
        dl.validate_drivers(session, ["VER", "LEC"])


def test_driver_labels_include_full_names(loaded_session):
    labels = dl.get_driver_labels(loaded_session)
    assert labels["VER"] == "VER - Max Verstappen"
    assert set(labels) == {"VER", "NOR", "LEC"}


def test_driver_labels_fall_back_to_codes_without_results(loaded_session):
    loaded_session.results = None
    assert dl.get_driver_labels(loaded_session) == {"LEC": "LEC", "NOR": "NOR", "VER": "VER"}


def test_describe_session(loaded_session):
    assert dl.describe_session(loaded_session) == "2024 Test Grand Prix - Qualifying"
    assert dl.describe_session(object()) == "F1 session"
