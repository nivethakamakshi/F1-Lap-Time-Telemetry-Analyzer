"""Pytest configuration: makes the project root importable and forces a headless backend."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
