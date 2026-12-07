"""
A store whose readings give the numbers in sample_values.json, read through the same code
the website runs. The clock is Fri, Nov 13, 2026, 4:15 PM Pacific.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from strawberrywatch import inventory as inv
from strawberrywatch.support_modules.qc_tests import GOOD
from strawberrywatch.watch.store import Store

PACIFIC = ZoneInfo("America/Los_Angeles")
SAMPLE = json.loads((Path(__file__).parent / "sample_values.json").read_text())
TEMP, COND, DEPTH = "Meter_Hydros21_Temp", "Meter_Hydros21_Cond", "Meter_Hydros21_Depth"

NOW = datetime(2026, 11, 13, 16, 15, tzinfo=PACIFIC)
LAST_READING = datetime(2026, 11, 13, 16, 0, tzinfo=PACIFIC)
QUARTER = timedelta(minutes=15)
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Latest temperature at each site that's reporting, lowest 12.2 and highest 14.3
TEMPERATURE = {
    "botanical_garden": 12.2,
    "south_fork_0": 12.6,
    "south_fork_1": 12.9,
    "south_fork_2": 13.3,
    "south_fork_3": 13.6,
    "kingman_hall": 12.8,
    "university_house": 13.0,
    "north_fork_0": 13.4,
    "scnf010": 13.1,
    "oxford": 14.3,
}
LATEST_CONDUCTIVITY = {"botanical_garden": 402, "south_fork_3": 512, "scnf010": 575}
DRY = {
    "botanical_garden": 380,
    "south_fork_0": 405,
    "south_fork_1": 440,
    "south_fork_2": 470,
    "south_fork_3": 485,
    "kingman_hall": 500,
    "university_house": 515,
    "north_fork_0": 540,
    "scnf010": 555,
    "oxford": 520,
}
# Slots left out of the last 7 full days, as {site: {day: slots kept}}
KEPT = {
    "south_fork_1": {date(2026, 11, 10): 92},
    "oxford": {date(2026, 11, 9): 95},
    "university_house": {date(2026, 11, 11): 38, date(2026, 11, 12): 0, date(2026, 11, 13): 0},
}


def at(text):
    return datetime.fromisoformat(text)


def ticks(start, end, step=QUARTER):
    t = start
    while t <= end:
        yield t
        t += step


def four_a_day(year, month):
    """Midnight, 6 AM, noon and 6 PM on days 2 to 28, so no month spills into another's window."""
    for day in range(2, 29):
        for hour in (0, 6, 12, 18):
            yield datetime(year, month, day, hour, tzinfo=PACIFIC)


class Rows:
    def __init__(self):
        self.rows = {}

    def add(self, site, col, when, value):
        self.rows[(site, col, when.timestamp())] = value

    def save(self, store):
        store.save_raw(
            [(*key, v) for key, v in self.rows.items()], "sql", fetched_at=NOW.timestamp()
        )
        by_site = {}
        for site, col, when in self.rows:
            by_site.setdefault(site, []).append((col, when, GOOD, None, NOW.timestamp()))
        for site, rows in by_site.items():
            times = [r[1] for r in rows]
            store.save_screened(site, min(times), max(times), rows, NOW.timestamp())


def _wickson_history(rows):
    page = SAMPLE["today_page"]["this_time_of_year"]
    band = page["past_years_middle_half_c"]
    this_year = page["this_year_monthly_c"]
    monthly = SAMPLE["water_chemistry_page"]["wickson_monthly_conductivity_us_cm"]
    for year in range(2021, 2027):
        for month in range(1, 13):
            if (year, month) < (2021, 5) or (year, month) > (2026, 10):
                continue
            name = MONTHS[month - 1]
            for when in four_a_day(year, month):
                if year < 2026:
                    low, high = band[name]
                    rows.add("scnf010", TEMP, when, low if when.hour < 12 else high)
                else:
                    rows.add("scnf010", TEMP, when, this_year[name])
                dry = year == 2026 and month in (9, 10)
                rows.add("scnf010", COND, when, DRY["scnf010"] if dry else monthly[name])


def _dry_weather(rows):
    for site, value in DRY.items():
        if site == "scnf010":
            continue
        for month in (9, 10):
            for when in four_a_day(2026, month):
                rows.add(site, COND, when, value)


def _storms(rows, weather):
    for storm in SAMPLE["water_chemistry_page"]["storms_newest_first"]:
        start = at(storm["window_start"])
        before = storm["before_the_storm_us_cm"]
        # The 6 hours before the first rain can start before the chart does
        for i in range(1, 25):
            rows.add("south_fork_3", COND, start - i * QUARTER, before)
        for i, (mm, value) in enumerate(
            zip(
                storm["rain_mm_every_15_min"], storm["conductivity_us_cm_every_15_min"], strict=True
            )
        ):
            when = start + i * QUARTER
            rows.add("south_fork_3", COND, when, value)
            if mm:
                weather.append((when.timestamp(), mm))


def _last_week(rows):
    depth = {
        at(t): cm for t, cm in SAMPLE["today_page"]["this_week"]["depth_cm_weill_hall_every_15_min"]
    }
    first_depth = min(depth)
    start = datetime(2026, 11, 6, tzinfo=PACIFIC)
    for site, temperature in TEMPERATURE.items():
        kept_by_day = {}
        for when in ticks(start, LAST_READING):
            keep = KEPT.get(site, {}).get(when.date())
            if keep is not None:
                kept_by_day[when.date()] = kept_by_day.get(when.date(), 0) + 1
                if kept_by_day[when.date()] > keep:
                    continue
            rows.add(site, TEMP, when, temperature)
            if site == "south_fork_3":
                cm = depth.get(when, 11.0 if when < first_depth else None)
                if cm is not None:
                    rows.add(site, DEPTH, when, cm * 10)
                # Weill Hall's conductivity in the storm windows comes from _storms
                if when >= datetime(2026, 11, 8, 12, tzinfo=PACIFIC):
                    rows.add(site, COND, when, LATEST_CONDUCTIVITY[site])
            else:
                rows.add(site, DEPTH, when, 100.0)
                rows.add(site, COND, when, LATEST_CONDUCTIVITY.get(site, 450))


def _rain(weather):
    # The record starts Oct 1, 2015, and every past rain year had 55 mm by Nov 13
    weather.append((datetime(2015, 10, 1, tzinfo=PACIFIC).timestamp(), 0.0))
    for year in range(2015, 2026):
        for i in range(11):
            weather.append(
                ((datetime(year, 10, 20, 6, tzinfo=PACIFIC) + i * QUARTER).timestamp(), 5.0)
            )
    # Drizzle, under the real rain cutoff, that makes up the rest of the 61 mm since Oct 1
    for day in (2, 3, 4, 5, 6, 7, 8, 9, 10, 18, 19, 20, 21, 22, 23):
        weather.append((datetime(2026, 10, day, 12, tzinfo=PACIFIC).timestamp(), 1.9))


def inventory():
    """The real inventory with oxygen switched off. Every row then measures temperature, conductivity and depth."""
    text = Path(inv._yaml_path()).read_text()
    text = text.replace(
        "south_fork_3:      {ctd: yes, do: yes", "south_fork_3:      {ctd: yes, do: no"
    )
    text = text.replace(
        "scnf010:           {ctd: yes, do: yes", "scnf010:           {ctd: yes, do: no"
    )
    return inv.from_text(text)


def build(folder):
    """A store in folder holding the sample readings, rain and one finished ingest."""
    store = Store(folder)
    rows, weather = Rows(), []
    _wickson_history(rows)
    _dry_weather(rows)
    _storms(rows, weather)
    _last_week(rows)
    _rain(weather)
    for site in ("university_house", "oxford"):
        rows.add(site, TEMP, datetime(2025, 5, 22, 7, 45, tzinfo=PACIFIC), 16.2)
    rows.save(store)
    store.save_weather(sorted(weather), fetched_at=NOW.timestamp())
    ingest = store.start_ingest(NOW.timestamp() - 60)
    store.finish_ingest(ingest, True, "", len(rows.rows), finished_at=NOW.timestamp())
    return store


def clock():
    return NOW.timestamp()
