"""End-to-end smoke tests of the Streamlit dashboard using Streamlit's AppTest.

FastF1 is replaced by offline fakes, so the whole UI flow (load session, pick
drivers, render every tab) is exercised without network access.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import data_loader as dl
from tests.fakes import FakeSession, make_event_schedule, make_laps_frame

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "main.py"
TIMEOUT_S = 90


def _build_app(monkeypatch, tmp_path, session: FakeSession) -> AppTest:
    import config

    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "DEFAULT_DATA_SOURCE", "fastf1")
    monkeypatch.setattr(dl, "enable_cache", lambda *args, **kwargs: None)
    monkeypatch.setattr(dl.fastf1, "get_event_schedule", lambda year, **kw: make_event_schedule())
    monkeypatch.setattr(dl.fastf1, "get_session", lambda *args: session)
    st.cache_data.clear()
    st.cache_resource.clear()
    return AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S)


def _selectbox(app: AppTest, label: str):
    return next(box for box in app.sidebar.selectbox if box.label == label)


def _all_markdown(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown)


def _images(app: AppTest) -> int:
    return len(app.get("image"))


def test_initial_page_prompts_user_to_load_a_session(monkeypatch, tmp_path):
    app = _build_app(monkeypatch, tmp_path, FakeSession()).run()
    assert not app.exception
    assert any("Load session" in info.value for info in app.info)
    assert [box.label for box in app.sidebar.selectbox] == [
        "Data source", "Season", "Grand Prix", "Session",
    ]


def test_loaded_session_renders_all_tabs_and_plots(monkeypatch, tmp_path):
    app = _build_app(monkeypatch, tmp_path, FakeSession()).run()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert [tab.label for tab in app.tabs] == ["Lap Times", "Sectors", "Telemetry", "Summary"]
    assert {"Driver 1", "Driver 2", "Telemetry lap"} <= {b.label for b in app.sidebar.selectbox}

    # lap-time line + lap delta + sector bar + speed delta + 5 telemetry channels
    assert _images(app) == 9
    text = _all_markdown(app)
    assert "Lap times" in text and "Telemetry" in text
    assert list((tmp_path / "plots").glob("*.png")), "plots should be saved to disk"


def test_changing_drivers_updates_the_summary(monkeypatch, tmp_path):
    app = _build_app(monkeypatch, tmp_path, FakeSession()).run()
    app.sidebar.button[0].click().run()
    _selectbox(app, "Driver 1").select("VER")
    _selectbox(app, "Driver 2").select("NOR").run()

    assert not app.exception
    text = _all_markdown(app)
    assert "VER vs NOR" in text
    assert "Fastest lap: NOR is quicker by 0.200 s" in text


def test_same_driver_twice_shows_a_warning(monkeypatch, tmp_path):
    app = _build_app(monkeypatch, tmp_path, FakeSession()).run()
    app.sidebar.button[0].click().run()
    _selectbox(app, "Driver 1").select("VER")
    _selectbox(app, "Driver 2").select("VER").run()
    assert not app.exception
    assert any("two different drivers" in w.value for w in app.warning)


def test_telemetry_unavailable_falls_back_gracefully(monkeypatch, tmp_path):
    session = FakeSession(laps=make_laps_frame(has_telemetry=False))
    app = _build_app(monkeypatch, tmp_path, session).run()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert any("Telemetry is unavailable" in w.value for w in app.warning)
    assert _images(app) == 3  # lap-time line, lap delta and sector bar still render
    assert "Telemetry is unavailable" in _all_markdown(app)


def test_load_failure_is_shown_as_an_error(monkeypatch, tmp_path):
    session = FakeSession(load_error=ConnectionError("timing API unreachable"))
    app = _build_app(monkeypatch, tmp_path, session).run()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert any("timing API unreachable" in e.value for e in app.error)


@pytest.mark.parametrize("filter_label", ["Accurate laps only"])
def test_filter_checkbox_that_removes_all_laps_is_reported(monkeypatch, tmp_path, filter_label):
    laps = make_laps_frame()
    laps["IsAccurate"] = False
    app = _build_app(monkeypatch, tmp_path, FakeSession(laps=laps)).run()
    app.sidebar.button[0].click().run()
    next(c for c in app.sidebar.checkbox if c.label == filter_label).check().run()

    assert not app.exception
    assert any("No valid laps" in e.value for e in app.error)


# --------------------------------------------------------------------------- #
# Other data sources
# --------------------------------------------------------------------------- #
def test_demo_source_runs_end_to_end_without_any_mocking(monkeypatch, tmp_path):
    """The demo source needs no network, account or fakes: the real pipeline renders every plot."""
    import config

    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "DEFAULT_DATA_SOURCE", "demo")
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S).run()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert any("Demo mode" in w.value for w in app.warning)
    assert _images(app) == 10  # + the track-dominance map
    assert "ALP vs BET" in _all_markdown(app)


def test_openf1_source_end_to_end_with_mocked_api(monkeypatch, tmp_path):
    """Full dashboard flow on the OpenF1 source, using the offline API fake."""
    import config
    from src import openf1_loader
    from tests.fake_openf1 import FakeOpenF1

    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "DEFAULT_DATA_SOURCE", "openf1")
    monkeypatch.setattr(openf1_loader, "_fetch", FakeOpenF1())
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S).run()
    _selectbox(app, "Season").select(2024).run()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert _images(app) == 10  # position data came from the mocked /location endpoint
    assert "Bahrain Grand Prix" in " ".join(s.value for s in app.subheader)


def test_favourite_driver_is_preselected_and_credit_line_is_shown(monkeypatch, tmp_path):
    import config

    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "DEFAULT_DATA_SOURCE", "demo")
    monkeypatch.setattr(config, "FAVOURITE_DRIVER", "cha")
    monkeypatch.setattr(config, "BUILDER_NAME", "Test Builder")
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S).run()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert _selectbox(app, "Driver 1").value == "CHA"
    assert _selectbox(app, "Driver 2").value != "CHA"
    text = _all_markdown(app)
    assert "CHA vs" in text and "Built by <b>Test Builder</b>" in text
    assert "timing" in text.lower()  # the timing screen heading and key are rendered


def test_teammates_still_render_every_plot(monkeypatch, tmp_path):
    import config

    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "DEFAULT_DATA_SOURCE", "demo")
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_S).run()
    app.sidebar.button[0].click().run()
    _selectbox(app, "Driver 1").select("ALP")
    _selectbox(app, "Driver 2").select("CHA").run()  # both drive for the invented "Vortex Racing"

    assert not app.exception and not app.error
    assert _images(app) == 10
