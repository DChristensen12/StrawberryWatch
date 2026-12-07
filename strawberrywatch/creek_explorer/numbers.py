"""The arithmetic behind the pages: storms, middle values and ranges. Plain functions on pandas series."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PACIFIC = ZoneInfo("America/Los_Angeles")
# A dry spell this long ends a storm
STORM_GAP = pd.Timedelta(hours=6)
QUARTER = pd.Timedelta(minutes=15)
# Readings further apart than this break a chart line
LINE_GAP = pd.Timedelta(minutes=30)


@dataclass(frozen=True)
class Storm:
    start: pd.Timestamp  # the first reading with rain
    end: pd.Timestamp  # the last one
    total: float


def storms(rain):
    """Every run of rain with no dry gap of 6 hours or more, oldest first."""
    wet = rain[rain > 0]
    if wet.empty:
        return []
    out = []
    start = previous = wet.index[0]
    total = 0.0
    for when, mm in wet.items():
        if when - previous >= STORM_GAP:
            out.append(Storm(start, previous, total))
            start, total = when, 0.0
        total += mm
        previous = when
    out.append(Storm(start, previous, total))
    return out


def real(all_storms, cutoff_mm):
    """The storms whose total reached the real rain cutoff."""
    return [s for s in all_storms if s.total >= cutoff_mm]


def middle(values):
    """The median, or None with nothing to take it of."""
    values = np.asarray(values, dtype=float)
    return None if values.size == 0 else float(np.median(values))


def middle_to_five(values):
    """The median rounded to the nearest 5, halves going up."""
    return 5 * int(np.floor(middle(values) / 5 + 0.5))


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q))


def local(when):
    return pd.Timestamp(when).tz_convert(PACIFIC)


def midnight(day):
    """12:00 AM Pacific on a calendar day, as a UTC-aware timestamp."""
    return pd.Timestamp(datetime.combine(day, time()), tz=PACIFIC)


def day_numbers(index):
    """Each time's Pacific calendar day as a whole number, for counting the days with readings."""
    # Days from the wall clock. Much quicker than normalize() on times with a time zone
    wall = index.tz_convert(PACIFIC).tz_localize(None)
    return wall.as_unit("ns").asi8 // (86400 * 10**9)


def before(series, when, hours=6):
    """The series over the hours before when, not counting when itself."""
    return series[(series.index >= when - pd.Timedelta(hours=hours)) & (series.index < when)]


def latest(series, now, hours):
    """(time, value) of the newest reading within the last hours, or None when there isn't one."""
    recent = series[(series.index > now - pd.Timedelta(hours=hours)) & (series.index <= now)]
    if recent.empty:
        return None
    return recent.index[-1], float(recent.iloc[-1])


def rising(series):
    """Whether the newest reading is at least 0.5 cm above the one 30 minutes earlier."""
    if series.empty:
        return False
    newest = series.index[-1]
    # A logger's clock wanders by seconds, so the earlier reading is matched to within 2 minutes
    earlier = series[
        abs(series.index - (newest - pd.Timedelta(minutes=30))) <= pd.Timedelta(minutes=2)
    ]
    return not earlier.empty and series.iloc[-1] - earlier.iloc[-1] >= 0.5


def segments(series, gap=LINE_GAP):
    """The series in pieces, split wherever readings are more than gap apart, one chart line each."""
    if series.empty:
        return []
    breaks = np.flatnonzero((series.index[1:] - series.index[:-1]) > gap) + 1
    return [series.iloc[a:b] for a, b in zip([0, *breaks], [*breaks, len(series)], strict=True)]


def rain_year_start(day):
    """Oct 1 of the rain year a day falls in."""
    return date(day.year if day.month >= 10 else day.year - 1, 10, 1)


def same_day_in(year_start, today):
    """The day after today's month and day in the rain year starting year_start, as the end of a sum."""
    year = year_start.year if today.month >= 10 else year_start.year + 1
    if today.month == 2 and today.day == 29 and not calendar.isleap(year):
        return date(year, 3, 1)
    return date(year, today.month, today.day) + timedelta(days=1)


def usual_by_now(rain, today, min_years=10):
    """
    The middle value, over every complete past rain year in the record, of rain from Oct 1
    through today's month and day. None with fewer than min_years complete years.
    """
    if rain.empty:
        return None
    first = local(rain.index[0]).date()
    this_year = rain_year_start(today)
    totals = []
    for year in range(first.year - 1, this_year.year):
        start = date(year, 10, 1)
        if start < first or date(year + 1, 10, 1) > this_year:
            continue
        end = same_day_in(start, today)
        part = rain[(rain.index >= midnight(start)) & (rain.index < midnight(end))]
        totals.append(float(part.sum()))
    if len(totals) < min_years:
        return None
    return middle(totals)


def slots_in(day):
    """How many 15 minute slots a Pacific calendar day has: 96, or 92 and 100 when the clocks change."""
    return int((midnight(day + timedelta(days=1)) - midnight(day)) / QUARTER)


def slots_filled(times, day):
    """How many of a day's 15 minute slots have at least one reading."""
    start, end = midnight(day), midnight(day + timedelta(days=1))
    inside = times[(times >= start) & (times < end)]
    return len({int((t - start) / QUARTER) for t in inside})


def year_position(when):
    """Where a date sits on a Jan to Dec axis, from 0 to 1."""
    days = calendar.monthrange(when.year, when.month)[1]
    return (when.month - 1 + when.day / days) / 12


def month_middle(month):
    """The middle of a month on the Jan to Dec axis, month counted from 0."""
    return (month + 0.5) / 12


@dataclass
class Band:
    low: dict  # {month: 25th percentile}
    high: dict  # {month: 75th percentile}
    middle: dict  # {month: 50th percentile}, for the text alternative
    first: int | None
    last: int | None


def past_years_band(series, this_year, window_days=14, min_days=10, min_years=3):
    """
    The middle half of past years' readings within window_days of the 15th of each month.
    A year counts toward a month with readings on min_days days of that window, and a month
    is drawn once min_years years count.
    """
    series = series.sort_index()
    local_years = series.index.tz_convert(PACIFIC).year
    past = sorted(set(local_years[local_years < this_year]))
    # Worked out once, since every window below counts days
    days = day_numbers(series.index)
    values = series.to_numpy()
    band = Band({}, {}, {}, None, None)
    counted = set()
    for month in range(12):
        pooled, years = [], []
        for year in past:
            centre = date(year, month + 1, 15)
            start = midnight(centre - timedelta(days=window_days))
            end = midnight(centre + timedelta(days=window_days + 1))
            a, b = series.index.searchsorted(start), series.index.searchsorted(end)
            if len(np.unique(days[a:b])) < min_days:
                continue
            pooled.append(values[a:b])
            years.append(year)
        if len(years) < min_years:
            continue
        month_values = np.concatenate(pooled)
        band.low[month] = percentile(month_values, 25)
        band.high[month] = percentile(month_values, 75)
        band.middle[month] = percentile(month_values, 50)
        counted.update(years)
    if counted:
        band.first, band.last = min(counted), max(counted)
    return band


def monthly_middles(series, year, before_month, min_days=10):
    """{month: middle value} for each complete month of year before before_month with readings on min_days days."""
    out = {}
    local_index = series.index.tz_convert(PACIFIC)
    this_year = local_index.year == year
    months = local_index.month
    days = day_numbers(series.index)
    for month in range(before_month):
        mask = this_year & (months == month + 1)
        if len(np.unique(days[mask])) >= min_days:
            out[month] = middle(series[mask].to_numpy())
    return out


def axis_with_margin(values, low=6, high=21, step=5):
    """The year chart's y range: 6 to 21 °C unless a value falls outside, then widened to multiples of 5."""
    values = [v for v in values if v is not None]
    if not values or (min(values) >= low and max(values) <= high):
        return low, high
    return step * np.floor((min(values) - 1) / step), step * np.ceil((max(values) + 1) / step)


def widen(values, low, high, step=100):
    """low and high moved out in steps until every value fits."""
    for v in values:
        while v < low:
            low -= step
        while v > high:
            high += step
    return low, high


def back_to(series, after, target, until):
    """The first reading after a time that's at or above target, before until, as a timestamp, or None."""
    later = series[(series.index > after) & (series.index < until) & (series >= target)]
    return None if later.empty else later.index[0]
