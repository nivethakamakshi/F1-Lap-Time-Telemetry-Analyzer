"""FastF1-like containers shared by the OpenF1 and demo data sources.

The analysis modules only rely on a small surface of FastF1's objects:

* ``session.laps`` - a DataFrame whose rows expose ``get_car_data()``;
* ``session.results``, ``session.event``, ``session.name`` - for labels;
* car data frames with an ``add_distance()`` method.

These classes provide exactly that, so any data source that can fill them works
with every analysis function and with the dashboard unchanged.

Telemetry is fetched lazily: each lap row carries a ``ProviderKey`` that points
to a registered *provider* function, which downloads or generates the raw car
data for that one lap on demand.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import pandas as pd

TelemetryProvider = Callable[[Any], pd.DataFrame]

_PROVIDERS: Dict[str, TelemetryProvider] = {}


def register_provider(key: str, provider: TelemetryProvider) -> None:
    """Register the function that supplies raw car data for laps tagged with ``key``."""
    _PROVIDERS[key] = provider


class CarData(pd.DataFrame):
    """Car telemetry with a ``Date`` column and FastF1-style ``add_distance``."""

    @property
    def _constructor(self) -> type:
        return CarData

    def add_distance(self) -> "CarData":
        """Return a copy with ``Distance`` (m) integrated from speed (km/h) over time.

        This is the same method FastF1 uses: distance is the running sum of
        ``speed * dt``. It is derived from measured values, not interpolated.
        """
        out = self.copy()
        seconds = out["Date"].diff().dt.total_seconds().fillna(0.0)
        out["Distance"] = (out["Speed"].astype("float64") / 3.6 * seconds).cumsum()
        return out


class Lap(pd.Series):
    """One lap row that can fetch its own car data."""

    @property
    def _constructor(self) -> type:
        return Lap

    @property
    def _constructor_expanddim(self) -> type:
        return Laps

    def get_car_data(self, **kwargs: Any) -> CarData:
        """Fetch raw car data for this lap.

        Raises:
            RuntimeError: If no provider is registered for the lap or the
                provider cannot supply data.
        """
        provider = _PROVIDERS.get(str(self.get("ProviderKey")))
        if provider is None:
            raise RuntimeError(
                "No telemetry source is attached to this lap. Reload the session."
            )
        return CarData(provider(self))


class Laps(pd.DataFrame):
    """Laps table whose rows are :class:`Lap` objects."""

    @property
    def _constructor(self) -> type:
        return Laps

    @property
    def _constructor_sliced(self) -> type:
        return Lap


class SimpleSession:
    """Minimal stand-in for a loaded ``fastf1.core.Session``."""

    def __init__(
        self,
        laps: pd.DataFrame,
        results: Optional[pd.DataFrame],
        name: str,
        event_name: str,
        event_date: pd.Timestamp,
    ) -> None:
        self.laps = laps
        self.results = results
        self.name = name
        self.event = pd.Series({"EventName": event_name, "EventDate": event_date})

    def load(self, **kwargs: Any) -> None:
        """Data is loaded on construction; kept for interface compatibility."""
