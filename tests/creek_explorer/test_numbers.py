"""The arithmetic, on small hand-made series where the answer is known."""

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from strawberrywatch.creek_explorer import numbers as nb
from strawberrywatch.creek_explorer import wording as w

PACIFIC = nb.PACIFIC


def series(pairs):
    """A series from [(Pacific datetime, value)]."""
    index = pd.DatetimeIndex([pd.Timestamp(t, tz=PACIFIC) for t, _ in pairs]).tz_convert("UTC")
    return pd.Series([v for _, v in pairs], index=index, dtype=float)


def every_quarter(start, values):
    return series([(start + timedelta(minutes=15 * i), v) for i, v in enumerate(values)])


@pytest.mark.parametrize(
    ("value", "whole", "five", "decimal"),
    [(0.5, 1, 0, "0.5"), (2.5, 3, 5, "2.5"), (12.45, 12, 10, "12.5"), (57.5, 58, 60, "57.5")],
)
def test_rounding_takes_halves_up(value, whole, five, decimal):
    assert w.whole(value) == whole
    assert w.nearest_five(value) == five
    assert w.one_decimal(value) == decimal


def test_middle_values():
    assert nb.middle([3, 1, 2]) == 2
    assert nb.middle([4, 1, 2, 3]) == 2.5
    assert nb.middle([]) is None
    assert nb.middle_to_five([512, 518, 520]) == 520
    assert nb.middle_to_five([402, 403]) == 405


def test_storms_split_on_six_dry_hours():
    start = datetime(2026, 11, 7, 3)
    rain = series(
        [
            (start, 1.0),
            (start + timedelta(hours=5, minutes=45), 2.0),  # still the same storm
            (start + timedelta(hours=11, minutes=45), 0.4),  # 6 hours dry, a new one
            (start + timedelta(hours=14), 0.0),
        ]
    )
    found = nb.storms(rain)
    assert [(s.total, nb.local(s.start).hour) for s in found] == [(3.0, 3), (0.4, 14)]
    assert nb.local(found[0].end) == pd.Timestamp(
        start + timedelta(hours=5, minutes=45), tz=PACIFIC
    )
    assert nb.real(found, 2.0) == found[:1]
    assert nb.storms(series([(start, 0.0)])) == []


def test_rising_compares_with_half_an_hour_earlier():
    start = datetime(2026, 11, 7, 3)
    assert nb.rising(every_quarter(start, [10.0, 10.2, 10.5]))
    assert not nb.rising(every_quarter(start, [10.0, 10.2, 10.4]))
    # Without a reading 30 minutes back there's nothing to compare with
    assert not nb.rising(series([(start, 10.0), (start + timedelta(hours=2), 20.0)]))


def test_segments_break_on_gaps_over_half_an_hour():
    start = datetime(2026, 11, 7)
    s = series([(start, 1), (start + timedelta(minutes=30), 2), (start + timedelta(minutes=61), 3)])
    assert [len(part) for part in nb.segments(s)] == [2, 1]


def test_back_near_its_starting_level():
    before, low = 520, 345
    start = datetime(2026, 11, 7, 6)
    values = [345] + [400] * 34 + [468, 470]  # 90% of 520 is 468, reached 8.75 hours on
    s = every_quarter(start, values)
    low_time = s.index[0]
    back = nb.back_to(s, low_time, 0.9 * before, low_time + pd.Timedelta(days=7))
    assert w.back_near((back - low_time) / pd.Timedelta(hours=1)) == "8.8 h after the low"
    assert w.drop(before, low) == "34%"
    # The next storm comes before it gets back
    assert nb.back_to(s, low_time, 0.9 * before, s.index[10]) is None


def test_band_is_the_middle_half_of_past_years():
    pairs = []
    for year in (2021, 2022, 2023):
        for day in range(1, 29):
            pairs.append((datetime(year, 1, day, 6), 8.0))
            pairs.append((datetime(year, 1, day, 18), 12.0))
    # Only 5 days in 2024, too few to count
    pairs += [(datetime(2024, 1, day, 12), 30.0) for day in range(1, 6)]
    band = nb.past_years_band(series(pairs), 2026)
    assert band.low == {0: 8.0}
    assert band.high == {0: 12.0}
    assert band.middle == {0: 10.0}
    assert (band.first, band.last) == (2021, 2023)


def test_band_needs_three_years():
    pairs = [(datetime(y, 1, d, 12), 9.0) for y in (2022, 2023) for d in range(1, 29)]
    band = nb.past_years_band(series(pairs), 2026)
    assert band.low == {}
    assert band.first is None


def test_monthly_middles_need_ten_days():
    pairs = [(datetime(2026, 1, d, 12), 9.0 + d) for d in range(1, 11)]
    pairs += [(datetime(2026, 2, d, 12), 9.0) for d in range(1, 10)]
    assert nb.monthly_middles(series(pairs), 2026, 10) == {0: 14.5}


def _rain_years(first_year):
    pairs = [(datetime(first_year, 10, 1), 0.0)]
    for year in range(first_year, 2026):
        pairs.append((datetime(year, 10, 20), float(10 * (year - 2015))))
        pairs.append((datetime(year, 12, 20), 500.0))  # after Nov 13, so not counted
    return series(pairs)


def test_day_numbers_split_days_at_pacific_midnight_across_clock_changes():
    # Every quarter hour through the night the clocks went back, Nov 1 2026
    readings = every_quarter(datetime(2026, 10, 31, 22, 0), range(400))
    days = nb.day_numbers(readings.index)
    local = readings.index.tz_convert(PACIFIC).normalize()
    assert len(set(days)) == local.nunique() == 6
    assert all((days[1:] == days[:-1]) == (local[1:] == local[:-1]))


def test_usual_rain_is_the_middle_of_past_rain_years():
    # Ten complete rain years, 2016 to 2025, with 10 to 100 mm by Nov 13
    assert nb.usual_by_now(_rain_years(2016), date(2026, 11, 13)) == 55.0
    assert nb.usual_by_now(_rain_years(2017), date(2026, 11, 13)) is None


def test_slots_follow_daylight_saving():
    assert nb.slots_in(date(2026, 11, 13)) == 96
    assert nb.slots_in(date(2026, 3, 8)) == 92
    assert nb.slots_in(date(2026, 11, 1)) == 100


def test_axes():
    assert nb.axis_with_margin([9.8, 17.9]) == (6, 21)
    assert nb.axis_with_margin([4.5, 17.9]) == (0, 20)
    assert nb.axis_with_margin([9.0, 22.5]) == (5, 25)
    assert nb.widen([120, 560], 150, 550) == (50, 650)


def test_year_positions():
    assert nb.year_position(date(2026, 11, 13)) == pytest.approx((10 + 13 / 30) / 12)
    assert nb.month_middle(0) == pytest.approx(0.5 / 12)
