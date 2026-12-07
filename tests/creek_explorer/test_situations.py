"""The pages on small stores, for the cases the sample store doesn't reach."""

from datetime import UTC, datetime, timedelta

import pytest

from strawberrywatch.creek_explorer import create_app
from strawberrywatch.watch.store import Store
from tests.creek_explorer import fixture
from tests.creek_explorer.fixture import COND, DEPTH, PACIFIC, TEMP, Rows

NOW = fixture.NOW


def explorer(folder, add=None, rain=(), now=NOW):
    """Creek Explorer on a store holding only what add puts in, with the clock at now."""
    store = Store(folder)
    rows = Rows()
    if add:
        add(rows)
    if rows.rows:
        rows.save(store)
    if rain:
        store.save_weather(
            sorted((t.timestamp(), mm) for t, mm in rain), fetched_at=now.timestamp()
        )
    ingest = store.start_ingest(now.timestamp() - 60)
    store.finish_ingest(ingest, True, "", len(rows.rows), finished_at=now.timestamp())
    return create_app(store=store, inventory=fixture.inventory(), clock=lambda: now.timestamp())


def pages(app):
    return app.extensions["creek_explorer"]["pages"]


def html(app, route="/"):
    return app.test_client().get(route).get_data(as_text=True)


def recent(rows, site, col, value, hours=4, now=NOW):
    """A reading every 15 minutes at a site over the hours up to now."""
    for i in range(hours * 4):
        rows.add(site, col, now - timedelta(minutes=15 * (i + 1)), value)


def test_nothing_saved_yet(tmp_path):
    app = explorer(tmp_path)
    today = pages(app).today()
    assert today["summary"] == "A quiet year on the creek. No sensors are reporting right now."
    assert today["last_rain"] == ("None on record", "")
    assert today["rain_since"] == "0 mm"
    assert today["usual"] is None
    assert today["temperature"] == ("No readings", "No sensors reporting right now")
    assert today["week"]["sentence"] == "A quiet week. No rain."
    assert today["week"]["peak"] is None
    page = html(app)
    assert "No reading from the Wickson Footbridge right now." in page
    assert "Usually" not in page


def test_no_storms_with_weill_hall_readings(tmp_path):
    page = html(explorer(tmp_path), "/water-chemistry/")
    assert "No storms with readings from Weill Hall yet." in page
    assert "data-storm-button" not in page
    assert page.count("No reading right now") == 3


def test_one_sensor_reporting(tmp_path):
    app = explorer(tmp_path, lambda rows: recent(rows, "south_fork_3", TEMP, 13.14))
    today = pages(app).today()
    assert today["summary"] == (
        "A quiet year on the creek. The water is 13.1 °C at Weill Hall. "
        "Some sensors aren't reporting right now, so this summary may be incomplete."
    )
    assert today["temperature"] == ("13.1 °C", "At Weill Hall")


def test_a_reading_older_than_two_hours_isnt_reporting(tmp_path):
    def add(rows):
        rows.add("south_fork_3", TEMP, NOW - timedelta(hours=2, minutes=15), 13.1)

    today = pages(explorer(tmp_path, add)).today()
    assert today["temperature"] == ("No readings", "No sensors reporting right now")


def test_every_sensor_reporting(tmp_path):
    def add(rows):
        for site, value in fixture.TEMPERATURE.items():
            recent(rows, site, TEMP, value)
        # A second variable at a site that's already reporting doesn't count it twice
        recent(rows, "botanical_garden", COND, 402)

    today = pages(explorer(tmp_path, add)).today()
    assert today["summary"] == "A quiet year on the creek. The water is 12.2 to 14.3 °C."
    assert today["temperature"] == ("12.2 to 14.3 °C", "Across the 10 sensors reporting")


def test_wickson_reporting_puts_today_on_the_year_chart(tmp_path):
    app = explorer(tmp_path, lambda rows: recent(rows, "scnf010", TEMP, 13.1))
    year = pages(app).today()["year"]
    assert year["dot"]["text"] == "Today, 13.1 °C"
    assert "No reading from the Wickson Footbridge right now." not in html(app)
    assert year["alt"].endswith("Today it is 13.1 °C.")


def test_raining_now(tmp_path):
    rain = [(NOW - timedelta(minutes=15 * i), 1.5) for i in range(1, 5)]

    def add(rows):
        # Weill Hall's depth climbing through the storm
        start = NOW - timedelta(hours=8)
        for i in range(32):
            when = start + timedelta(minutes=15 * i)
            rows.add("south_fork_3", DEPTH, when, 110.0 if i < 28 else 110.0 + 20 * (i - 27))

    today = pages(explorer(tmp_path, add, rain)).today()
    assert today["summary"].startswith("It's raining. The creek is rising")
    assert today["last_rain"] == ("Raining now", "6 mm so far")
    assert today["week"]["sentence"].endswith("and is still rising.")
    assert today["week"]["sentence"].startswith("6 mm of rain fell this afternoon.")


def test_rain_today_after_a_dry_spell(tmp_path):
    start = datetime(2026, 11, 13, 7, tzinfo=PACIFIC)
    rain = [(start + timedelta(minutes=15 * i), 1.0) for i in range(5)]

    def add(rows):
        for i in range(40):
            when = start - timedelta(hours=6) + timedelta(minutes=15 * i)
            rows.add("south_fork_3", DEPTH, when, 110.0 if i < 24 else 130.0)
        recent(rows, "south_fork_3", DEPTH, 120.0, hours=6)

    today = pages(explorer(tmp_path, add, rain)).today()
    assert today["summary"].startswith(
        "It rained 5 mm today. The creek is nearly back to where it was before the rain"
    )
    assert today["last_rain"] == ("Today", "5 mm")


def test_drizzle_under_the_cutoff_isnt_real_rain(tmp_path):
    rain = [(datetime(2026, 11, 12, 9, tzinfo=PACIFIC), 1.9)]
    today = pages(explorer(tmp_path, rain=rain)).today()
    assert today["last_rain"] == ("None on record", "")
    assert today["rain_since"] == "2 mm"


def test_the_sensor_table_counts_the_extra_hour_when_clocks_go_back(tmp_path):
    now = datetime(2026, 11, 5, 9, tzinfo=PACIFIC)
    # Adding to a Pacific time steps along the wall clock and skips the repeated hour, so step in UTC
    when = datetime(2026, 11, 1, tzinfo=PACIFIC).astimezone(UTC)
    end = datetime(2026, 11, 2, tzinfo=PACIFIC).astimezone(UTC)

    def add(rows):
        moment = when
        while moment < end:
            rows.add("botanical_garden", TEMP, moment, 12.0)
            moment += timedelta(minutes=15)

    app = explorer(tmp_path, add, now=now)
    row = pages(app).about()["groups"][0]["rows"][0]
    sunday_bar = row["bars"][3]
    assert sunday_bar["title"] == "Sun Nov 1: 100 of 100 readings"
    assert sunday_bar["height"] == "24px"
    assert row["alt"] == "6 of the last 7 full days were missing some readings."
    assert row["received"] == "14%"


def test_a_day_with_no_readings_gets_an_empty_bar(tmp_path):
    def add(rows):
        for i in range(48):
            rows.add(
                "oxford",
                TEMP,
                datetime(2026, 11, 12, tzinfo=PACIFIC) + timedelta(minutes=15 * i),
                14.0,
            )

    rows = pages(explorer(tmp_path, add)).about()["groups"][2]["rows"]
    oxford = rows[0]
    assert [bar["height"] for bar in oxford["bars"]] == [None] * 6 + ["12px"]
    assert oxford["bars"][6]["title"] == "Thu Nov 12: 48 of 96 readings"
    assert oxford["received"] == "7%"
    assert oxford["measures"] == "Temperature"


@pytest.mark.parametrize("missing", ["depth", "nothing"])
def test_this_week_falls_back_upstream(tmp_path, missing):
    def add(rows):
        if missing == "depth":
            recent(rows, "south_fork_2", DEPTH, 90.0, hours=24)

    week = pages(explorer(tmp_path, add)).today()["week"]
    if missing == "depth":
        assert week["title"] == "Water depth at South Fork 2, below Sather Gate, cm"
        assert (
            week["sentence"]
            == "A quiet week. No rain, and the creek at South Fork 2 stayed around 9 cm."
        )
    else:
        assert week["title"] == "Water depth at South Fork 3, Weill Hall, cm"
        assert week["sentence"] == "A quiet week. No rain."
