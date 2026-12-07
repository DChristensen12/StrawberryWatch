"""Readings for Creek Explorer. The only module that reads the store or fetches rain."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from strawberrywatch.support_modules.qc_tests import GOOD

logger = logging.getLogger(__name__)

# The raw level keeps the logger's column names. A table loaded by variable name works too
COLUMNS = {
    "temperature": ("Meter_Hydros21_Temp", "temperature"),
    "conductivity": ("Meter_Hydros21_Cond", "conductivity"),
    "depth": ("Meter_Hydros21_Depth", "depth"),
    "dissolved_oxygen": ("AtlasSci_DO", "dissolved_oxygen"),
}
# Depth is saved in millimeters and shown in centimeters
SCALE = {"depth": 0.1}
EARLIEST, LATEST = -1e12, 1e12
REAL_RAIN_MM = 2.0


def real_rain_mm():
    """The creek_explorer: real_rain_mm setting in settings.yaml, 2.0 mm when it's missing."""
    path = Path(__file__).resolve().parent.parent / "settings.yaml"
    try:
        block = (yaml.safe_load(path.read_text()) or {}).get("creek_explorer") or {}
        return float(block.get("real_rain_mm", REAL_RAIN_MM))
    except (OSError, yaml.YAMLError, TypeError, ValueError):
        return REAL_RAIN_MM


def _epoch(when):
    if when is None:
        return None
    return pd.Timestamp(when).timestamp()


def _series(points):
    if not points:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    times, values = zip(*sorted(points), strict=True)
    return pd.Series(values, index=pd.to_datetime(times, unit="s", utc=True), dtype=float)


class Readings:
    """The store as Creek Explorer sees it: readings that passed every check, what arrived, and rain."""

    def __init__(self, store):
        self.store = store

    def good(self, site, since=None, until=None, variables=tuple(COLUMNS)):
        """
        {variable: series} of the readings at a site that passed every check, in UTC.
        A reading held back or never sent is left out, and the gap it leaves stays a gap.
        """
        start = _epoch(since) if since is not None else EARLIEST
        end = _epoch(until) if until is not None else LATEST
        names = {name: variable for variable in variables for name in COLUMNS[variable]}
        points = {variable: [] for variable in variables}
        for row in self.store.raw_flagged(site, names, GOOD, start, end):
            variable = names[row["col"]]
            points[variable].append((row["time"], row["value"] * SCALE.get(variable, 1)))
        return {variable: _series(rows) for variable, rows in points.items()}

    def series(self, site, variable, since=None, until=None):
        """One variable's readings that passed every check, as good gives them."""
        return self.good(site, since, until, (variable,))[variable]

    def arrived(self, site, since, until):
        """When readings arrived at a site, any variable, whether or not they passed the checks."""
        rows = self.store.raw(site, _epoch(since), _epoch(until))
        return pd.to_datetime(sorted({row["time"] for row in rows}), unit="s", utc=True)

    def returned(self, site, since, until):
        """Which variables a site's feed sent over a window, for the Balance Hydrologics rows."""
        rows = self.store.raw(site, _epoch(since), _epoch(until))
        cols = {row["col"] for row in rows}
        return [v for v, names in COLUMNS.items() if cols & set(names)]

    def first_arrival(self, site):
        """When the first saved reading at a site was taken, or None."""
        first = self.store.raw_first(site)
        return None if first is None else pd.Timestamp(first, unit="s", tz="UTC")

    def has_arrivals_before(self, site, when):
        first = self.store.raw_first(site)
        return first is not None and first <= _epoch(when)

    def rain(self, since=None, until=None):
        """
        Rain in mm at each saved time, in UTC, with the dry times as 0.
        Every rain number on the pages comes through here. The pages name the Berkeley Lab
        weather station, but this reads the saved weather until that station's record is
        wired in. Swapping the source only takes a change here.
        """
        start = _epoch(since) if since is not None else EARLIEST
        end = _epoch(until) if until is not None else LATEST
        rows = self.store.weather_rows(start, end)
        return _series([(r["time"], r["rain_mm"]) for r in rows if r.get("rain_mm") is not None])

    def last_update(self):
        """When the last ingest that got readings finished, in epoch seconds, or None."""
        last = self.store.last_ingest(ok=True)
        return None if last is None else last["finished_at"]
