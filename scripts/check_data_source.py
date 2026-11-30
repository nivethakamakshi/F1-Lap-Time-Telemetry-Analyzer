"""Check that a data source works on this computer.

Usage (from the project root)::

    python scripts/check_data_source.py            # OpenF1, 2024 round 1, Qualifying
    python scripts/check_data_source.py demo       # offline demo data
    python scripts/check_data_source.py openf1 --year 2025 --round 3 --session Race

Each step prints OK or FAILED with the reason, so you can see exactly where a
problem is (network, sign-in, missing data) before opening the dashboard.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src import data_loader, lap_analysis, telemetry_analysis  # noqa: E402


def _step(label: str, action: Callable[[], str]) -> Optional[str]:
    """Run one step, print its outcome and return the detail (None on failure)."""
    try:
        detail = action()
    except Exception as exc:  # noqa: BLE001 - report any failure to the user
        print(f"  FAILED  {label}\n          {exc}")
        return None
    print(f"  OK      {label}: {detail}")
    return detail


def run(source: str, year: int, round_number: int, session_type: str) -> int:
    """Run all checks; return the number of failed steps."""
    print(f"Checking data source '{source}' ({config.DATA_SOURCES[source]})\n")
    failures = 0
    state: dict = {}

    def calendar() -> str:
        races = data_loader.list_grands_prix(year, source)
        return f"{len(races)} Grand Prix found for {year}"

    def load() -> str:
        state["session"] = data_loader.load_session(
            year, round_number, session_type, source=source
        )
        return data_loader.describe_session(state["session"])

    def drivers() -> str:
        state["drivers"] = data_loader.get_available_drivers(state["session"])
        return ", ".join(state["drivers"])

    def laps() -> str:
        first, second = state["drivers"][:2]
        out: List[str] = []
        for code in (first, second):
            valid = lap_analysis.get_valid_laps(state["session"].laps, code)
            stats = lap_analysis.compute_lap_stats(valid, code)
            out.append(f"{code} fastest {lap_analysis.format_lap_time(stats.fastest_s)}")
        return "; ".join(out)

    def telemetry() -> str:
        first, second = state["drivers"][:2]
        comparison = telemetry_analysis.build_telemetry_comparison(
            state["session"].laps, first, second
        )
        length = comparison.telemetry_a["Distance"].iloc[-1]
        return (
            f"{len(comparison.telemetry_a)} samples, lap length about {length:.0f} m, "
            f"{len(comparison.aligned)} aligned points"
        )

    steps = [
        ("Race calendar", calendar),
        ("Load session", load),
        ("Driver list", drivers),
        ("Lap times", laps),
        ("Telemetry", telemetry),
    ]
    for label, action in steps:
        if _step(label, action) is None:
            failures += 1
            if label in ("Race calendar", "Load session", "Driver list"):
                print("\n  Stopping: later steps need this one.")
                break
    print("\nAll good - run: streamlit run app/main.py" if not failures else
          f"\n{failures} step(s) failed. See the messages above.")
    return failures


def main() -> None:
    """Parse arguments and run the checks."""
    parser = argparse.ArgumentParser(description="Check an F1 data source.")
    parser.add_argument("source", nargs="?", default=config.DEFAULT_DATA_SOURCE,
                        choices=list(config.DATA_SOURCES))
    parser.add_argument("--year", type=int, default=config.DEMO_SEASON)
    parser.add_argument("--round", type=int, default=1, dest="round_number")
    parser.add_argument("--session", default=config.DEFAULT_SESSION_TYPE)
    args = parser.parse_args()
    sys.exit(1 if run(args.source, args.year, args.round_number, args.session) else 0)


if __name__ == "__main__":
    main()
