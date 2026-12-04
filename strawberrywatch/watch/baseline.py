"""
What a model calls normal, refitted at the first check after Pacific midnight
from the days before it. The creek moves between the dry and wet seasons, and a
normal fixed once in training alerted all winter.
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

PREF = "daily_fit:{}"
COLUMN = "Meter_Hydros21_Cond"
PACIFIC = ZoneInfo("America/Los_Angeles")


def midnight(now):
    """The last Pacific midnight at or before now, in seconds."""
    local = datetime.fromtimestamp(now, PACIFIC)
    return local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def above_floor(tables, floor):
    """The tables with conductivity under the floor blanked."""
    if floor is None:
        return tables
    out = {}
    for site, frame in tables.items():
        if COLUMN in frame:
            frame = frame.copy()
            # readings screened before the floor existed are stored as only suspect
            frame.loc[pd.to_numeric(frame[COLUMN], errors="coerce") < floor, COLUMN] = float("nan")
        out[site] = frame
    return out


def daily(store, now, name, read, fit, files=None, days=14):
    """
    A model's fit for the day now falls in, made at the first check after
    midnight from the days before it, and kept in the store's prefs. read(start,
    end) gives the screened tables and fit(tables, end) the fit. New files, by
    their fingerprints, are fitted again at the next check.
    """
    day = midnight(now)
    key = PREF.format(name)
    try:
        saved = json.loads(store.pref(key) or "{}")
    except ValueError:
        saved = {}
    if saved.get("day") == day and saved.get("files") == files:
        return saved.get("fit")
    end = pd.Timestamp(day, unit="s", tz="UTC")
    # a day more than the fit, for Water Strider's 12-hour level at the start
    fitted = fit(read(end - pd.Timedelta(days=days + 1), end), end)
    store.set_pref(key, json.dumps({"day": day, "files": files, "fit": fitted}))
    return fitted
