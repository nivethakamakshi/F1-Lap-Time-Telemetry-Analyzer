"""Shared pytest fixtures built from offline fakes."""

from __future__ import annotations

import pytest

from tests.fakes import FakeSession, make_laps_frame


@pytest.fixture
def laps_frame():
    """Fake three-driver laps table."""
    return make_laps_frame()


@pytest.fixture
def loaded_session():
    """A fake session that has already been loaded."""
    session = FakeSession()
    session.load()
    return session
