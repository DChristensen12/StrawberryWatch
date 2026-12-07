"""Every sentence that changes with the data, one row of each situation table at a time."""

from datetime import date, datetime

import pytest

from strawberrywatch.creek_explorer import wording as w

TODAY = date(2026, 11, 13)  # a Friday
SAT = date(2026, 11, 7)


def at(day, hour, minute=0):
    return datetime(day.year, day.month, day.day, hour, minute)


# Today, Part A


@pytest.mark.parametrize(
    ("raining", "days", "ended", "expected"),
    [
        (True, 3, SAT, "It's raining."),
        (False, 0, TODAY, "It rained 12 mm today."),
        (False, 1, date(2026, 11, 12), "It rained 12 mm yesterday."),
        (False, 2, date(2026, 11, 11), "No rain since Wednesday."),
        (False, 3, date(2026, 11, 10), "No rain for 3 days."),
        (False, 6, SAT, "No rain for 6 days."),
        (False, 7, date(2026, 11, 6), "A quiet week on the creek. No rain for 7 days."),
        (False, 29, date(2026, 10, 15), "A quiet week on the creek. No rain for 29 days."),
        (False, 30, date(2026, 10, 14), "A quiet month on the creek. No real rain since Oct 14."),
        (False, 364, date(2025, 11, 14), "A quiet month on the creek. No real rain since Nov 14."),
        (
            False,
            365,
            date(2025, 11, 13),
            "A quiet year on the creek. No real rain since Nov 13, 2025.",
        ),
        (False, None, None, "A quiet year on the creek."),
    ],
)
def test_part_a(raining, days, ended, expected):
    assert w.rain_part(raining, days, 12.4, ended) == expected


def test_storm_names():
    assert w.storm_name("It's raining.", at(SAT, 3)) == "the rain"
    assert w.storm_name("It rained 4 mm today.", at(SAT, 3)) == "the rain"
    assert w.storm_name("No rain for 6 days.", at(SAT, 3)) == "Saturday's storm"


# Today, Part B


@pytest.mark.parametrize(
    ("rising", "above", "expected"),
    [
        (True, 9.0, "The creek is rising"),
        (False, 3.1, "The creek is still higher than before Saturday's storm"),
        (False, 3.0, "The creek is nearly back to where it was before Saturday's storm"),
        (False, 0.6, "The creek is nearly back to where it was before Saturday's storm"),
        (False, 0.5, "The creek is back to where it was before Saturday's storm"),
        (False, -1.0, "The creek is back to where it was before Saturday's storm"),
    ],
)
def test_part_b(rising, above, expected):
    assert w.creek_part(rising, above, "Saturday's storm") == expected


# Today, water temperature and Part C


def test_water_range():
    assert w.water_range([("Weill Hall", 12.2), ("Oxford Street", 14.3)]) == "12.2 to 14.3 °C"
    assert w.water_range([("Weill Hall", 13.14)]) == "13.1 °C at Weill Hall"
    assert w.water_range([("Weill Hall", 13.04), ("Oxford Street", 12.96)]) == "13.0 °C"
    assert w.water_range([]) is None


@pytest.mark.parametrize(
    ("reporting", "expected"),
    [
        (10, ""),
        (9, "9 of 10 sensors are reporting."),
        (5, "5 of 10 sensors are reporting."),
        (4, "Some sensors aren't reporting right now, so this summary may be incomplete."),
        (1, "Some sensors aren't reporting right now, so this summary may be incomplete."),
        (0, "No sensors are reporting right now."),
    ],
)
def test_part_c(reporting, expected):
    assert w.sensors_part(reporting) == expected


def test_putting_it_together():
    assert w.summary(
        "No rain for 6 days.",
        "The creek is nearly back to where it was before Saturday's storm",
        "12.2 to 14.3 °C",
        "9 of 10 sensors are reporting.",
    ) == (
        "No rain for 6 days. The creek is nearly back to where it was before Saturday's storm, "
        "and the water is 12.2 to 14.3 °C. 9 of 10 sensors are reporting."
    )
    assert w.summary("No rain for 6 days.", None, "13.1 °C at Weill Hall", "") == (
        "No rain for 6 days. The water is 13.1 °C at Weill Hall."
    )
    assert w.summary("It's raining.", "The creek is rising", None, "") == (
        "It's raining. The creek is rising."
    )
    assert w.summary(
        "A quiet year on the creek.", None, None, "No sensors are reporting right now."
    ) == ("A quiet year on the creek. No sensors are reporting right now.")


# Today, the three numbers


@pytest.mark.parametrize(
    ("raining", "days", "started", "expected"),
    [
        (True, 2, TODAY, ("Raining now", "12 mm so far")),
        (False, 0, TODAY, ("Today", "12 mm")),
        (False, 1, date(2026, 11, 12), ("Yesterday", "12 mm")),
        (False, 6, SAT, ("6 days ago", "12 mm on Sat, Nov 7")),
        (False, 300, date(2026, 1, 17), ("300 days ago", "12 mm on Sat, Jan 17")),
        (False, 340, date(2025, 12, 8), ("340 days ago", "12 mm on Mon, Dec 8, 2025")),
        (False, 365, date(2025, 11, 13), ("Over a year ago", "12 mm on Nov 13, 2025")),
        (False, None, None, ("None on record", "")),
    ],
)
def test_last_rain_box(raining, days, started, expected):
    assert w.last_rain_box(raining, days, 12.4, started, TODAY) == expected


def test_rain_since_oct_1():
    assert w.rain_since(60.5) == "61 mm"
    assert w.usual_rain(56.0) == "Usually about 55 mm by now"
    assert w.usual_rain(57.5) == "Usually about 60 mm by now"
    assert w.usual_rain(2.4) == "Usually less than 5 mm by now"
    assert w.usual_rain(None) is None


def test_temperature_box():
    two = [("Weill Hall", 12.2), ("Oxford Street", 14.3)]
    assert w.temperature_box(two) == ("12.2 to 14.3 °C", "Across the 2 sensors reporting")
    assert w.temperature_box([("Weill Hall", 13.1)]) == ("13.1 °C", "At Weill Hall")
    same = [("Weill Hall", 13.04), ("Oxford Street", 12.96)]
    assert w.temperature_box(same) == ("13.0 °C", "Across the 2 sensors reporting")
    assert w.temperature_box([]) == ("No readings", "No sensors reporting right now")


# Today, This week


@pytest.mark.parametrize(
    ("started", "expected"),
    [
        (at(TODAY, 2), "early today"),
        (at(TODAY, 9), "this morning"),
        (at(TODAY, 13), "this afternoon"),
        (at(TODAY, 21), "this evening"),
        (at(date(2026, 11, 12), 5, 59), "early yesterday"),
        (at(date(2026, 11, 12), 6), "yesterday morning"),
        (at(date(2026, 11, 12), 12), "yesterday afternoon"),
        (at(date(2026, 11, 12), 18), "yesterday evening"),
        (at(SAT, 3), "early on Saturday"),
        (at(SAT, 11, 59), "on Saturday morning"),
        (at(SAT, 17, 59), "on Saturday afternoon"),
        (at(SAT, 23, 59), "on Saturday evening"),
    ],
)
def test_when(started, expected):
    assert w.when(started, TODAY) == expected


def test_week_rain():
    one = [(12.0, at(SAT, 3))]
    two = [(12.0, at(SAT, 3)), (4.4, at(TODAY, 9))]
    three = [(12.0, at(SAT, 3)), (4.4, at(TODAY, 9)), (3.0, at(SAT, 20))]
    assert w.week_rain(one, TODAY) == "12 mm of rain fell early on Saturday."
    assert w.week_rain(two, TODAY) == (
        "12 mm of rain fell early on Saturday, and 4 mm more this morning."
    )
    assert w.week_rain(three, TODAY) == (
        "12 mm of rain fell early on Saturday, and 7 mm more over 2 other storms."
    )
    assert w.week_rain([], TODAY) is None


@pytest.mark.parametrize(
    ("rising", "hours", "expected"),
    [
        (True, None, "is still rising."),
        (False, 4.2, "was back near its starting depth about 4 hours after the highest point."),
        (False, 1.2, "was back near its starting depth about 1 hour after the highest point."),
        (
            False,
            0.25,
            "was back near its starting depth less than an hour after the highest point.",
        ),
        (False, None, "is still coming down."),
    ],
)
def test_week_ending(rising, hours, expected):
    assert w.week_ending(rising, hours) == expected


def test_week_sentence():
    rain = "12 mm of rain fell early on Saturday."
    ending = w.week_ending(False, 4.0)
    assert w.week_sentence(rain, "Weill Hall", 11.0, 27.4, ending, None) == (
        "12 mm of rain fell early on Saturday. At Weill Hall the creek rose from 11 to 27 cm "
        "and was back near its starting depth about 4 hours after the highest point."
    )
    assert w.week_sentence(rain, "South Fork 2", 9.0, 20.0, "is still rising.", None) == (
        "12 mm of rain fell early on Saturday. At South Fork 2 the creek rose from 9 to 20 cm "
        "and is still rising."
    )
    assert w.week_sentence(None, "Weill Hall", None, None, None, 11.2) == (
        "A quiet week. No rain, and the creek at Weill Hall stayed around 11 cm."
    )
    assert w.week_sentence(rain, None, None, None, None, None) == rain


def test_week_alt():
    site = "South Fork 3, Weill Hall"
    head = "Rain and water depth at South Fork 3, Weill Hall, over the last 7 days."
    assert w.week_alt(site, 12.0, at(SAT, 3), 11.0, 27.0, 11.6, False, None) == (
        f"{head} 12 mm of rain fell early on Sat, Nov 7. The creek rose from 11 cm to 27 cm, "
        "then eased back to 12 cm."
    )
    assert w.week_alt(site, 12.0, at(SAT, 9), 11.0, 20.0, 20.0, True, None) == (
        f"{head} 12 mm of rain fell on Sat, Nov 7. The creek has risen from 11 cm to 20 cm so far."
    )
    assert w.week_alt(site, None, None, None, None, None, False, 11.0) == (
        f"{head} No rain fell. The creek stayed around 11 cm."
    )


def test_week_labels():
    assert w.rain_bar_title(at(SAT, 3), 1.0) == "Sat, Nov 7, 3:00 AM: 1.0 mm"
    assert w.rain_bar_title(at(SAT, 15), 0.25) == "Sat, Nov 7, 3:00 PM: 0.3 mm"
    assert w.day_tick(SAT) == "Sat 7"


# Today, This time of year


def test_year_chart_words():
    assert w.band_legend(2021, 2025) == "Middle half of past years, 2021 to 2025"
    assert w.today_label(13.1) == "Today, 13.1 °C"


@pytest.mark.parametrize(
    ("summer", "year", "today", "expected_tail"),
    [
        (
            "warmer",
            2026,
            13.1,
            " 2026 has followed the same shape, a little warmer in summer. Today it is 13.1 °C.",
        ),
        (
            "cooler",
            2026,
            13.1,
            " 2026 has followed the same shape, a little cooler in summer. Today it is 13.1 °C.",
        ),
        (None, 2026, 13.1, " 2026 has followed the same shape. Today it is 13.1 °C."),
        (None, None, 13.1, " Today it is 13.1 °C."),
        (None, 2026, None, " 2026 has followed the same shape."),
    ],
)
def test_year_alt(summer, year, today, expected_tail):
    head = (
        "Water temperature at the Wickson Footbridge through the year. In past years it was "
        "coolest in January, near 9.8 °C, and warmest in August, near 17.9 °C."
    )
    assert w.year_alt((0, 9.8), (7, 17.9), year, summer, today) == head + expected_tail


# Water chemistry


def test_conductivity_alt():
    rows = [("Rainwater (Davis)", "about 10 µS/cm"), ("Creek, Weill Hall", None)]
    assert w.conductivity_alt(rows) == (
        "Conductivity of rain, tap water and the creek. Rainwater (Davis): about 10 µS/cm. "
        "Creek, Weill Hall: no reading right now."
    )


def test_monthly_words():
    assert w.month_dot_title(0, 470) == "Jan: 470 µS/cm"
    assert w.monthly_detail((4, 2021), (9, 2026), False) == (
        "Each point is the middle value of all readings taken that month at the Wickson "
        "Footbridge, from May 2021 to October 2026. Our other sensors show the same pattern, "
        "but they don't have 3 years of data yet."
    )
    assert w.monthly_detail((4, 2021), (9, 2026), True).endswith("to October 2026.")
    # A tie goes to the earlier month, both ways
    values = {0: 470, 1: 470, 5: 600, 6: 600}
    assert w.monthly_alt(values) == (
        "Monthly conductivity at the Wickson Footbridge. Jan 470, Feb 470, Jun 600, Jul 600 µS/cm. "
        "Lowest in January, highest in June."
    )


def test_downhill_words():
    assert w.downhill_detail(2026).startswith(
        "Each bar is the middle value of readings from Sep 1 to Oct 31, 2026, skipping"
    )
    groups = [
        ("South Fork", [("Botanical Garden", 380)]),
        ("North Fork", []),
        ("Below the forks", [("Oxford Street", 520)]),
    ]
    assert w.downhill_alt(groups) == (
        "Dry-weather conductivity at each sensor, upstream first. South Fork: Botanical Garden "
        "380. Below the forks: Oxford Street 520 µS/cm."
    )


@pytest.mark.parametrize(
    ("hours", "reason", "expected"),
    [
        (8.75, None, "8.8 h after the low"),
        (3.0, None, "3 h after the low"),
        (None, "rain", "Not before the next rain"),
        (None, "week", "More than 7 days"),
    ],
)
def test_back_near(hours, reason, expected):
    assert w.back_near(hours, reason) == expected


def test_storm_words():
    assert w.storm_label(at(SAT, 3)) == "Nov 7, 2026"
    assert [w.storm_tick(at(SAT, h)) for h in (0, 6, 12, 18)] == [
        "Sat midnight",
        "Sat 6 AM",
        "Sat noon",
        "Sat 6 PM",
    ]
    assert w.drop(520, 345) == "34%"
    assert w.storm_alt("Nov 7, 2026", 520, 345, True) == (
        "Nov 7, 2026: conductivity at Weill Hall fell from 520 to 345 µS/cm during the storm, "
        "then climbed back."
    )
    assert w.storm_alt("Nov 7, 2026", 520, 345, False).endswith("during the storm.")


# About


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        (0, "All readings arrived on each of the last 7 full days."),
        (1, "1 of the last 7 full days was missing some readings."),
        (3, "3 of the last 7 full days were missing some readings."),
    ],
)
def test_bars_alt(missing, expected):
    assert w.bars_alt(missing) == expected


def test_sensor_table_words():
    assert w.bar_title(date(2026, 11, 6), 96, 96) == "Fri Nov 6: 96 of 96 readings"
    assert w.since(date(2025, 12, 3)) == "Dec 2025"
    assert w.measures(["temperature", "conductivity", "depth", "dissolved_oxygen"]) == (
        "Temperature, conductivity, depth, dissolved oxygen"
    )
    assert w.measures(["temperature", "depth"]) == "Temperature, depth"
    assert w.measures(["temperature", "conductivity", "depth", "ph"]).endswith(", pH")


# Formatting


def test_formatting():
    assert w.temperature(13.05) == "13.1 °C"
    assert w.conductivity(511.5) == "512 µS/cm"
    assert w.short_date(SAT) == "Sat, Nov 7"
    assert w.date_with_year(SAT) == "Nov 7, 2026"
    assert w.clock_time(at(TODAY, 16, 15)) == "4:15 PM"
    assert w.clock_time(at(TODAY, 0, 5)) == "12:05 AM"
    assert w.clock_time(at(TODAY, 12, 0)) == "12:00 PM"
    assert w.last_updated(at(TODAY, 16, 15)) == (
        "Last updated Fri, Nov 13, 2026, 4:15 PM · Provisional data, may change after review"
    )
    assert w.last_updated(None) == "Provisional data, may change after review"
