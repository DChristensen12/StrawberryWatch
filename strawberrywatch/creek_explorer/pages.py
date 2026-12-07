"""What each page shows, worked out from the readings: numbers, sentences and chart positions."""

from __future__ import annotations

import logging
import math
import time
from datetime import date, datetime, timedelta

import pandas as pd

from strawberrywatch.creek_explorer import numbers as nb
from strawberrywatch.creek_explorer import sites as st
from strawberrywatch.creek_explorer import wording as w

logger = logging.getLogger(__name__)

HOUR = pd.Timedelta(hours=1)
# How far back the per-ingest rain reaches. The last real storm is looked up in the whole record past this
RECENT_DAYS = 400
STORM_HOURS = 36
STORM_SLOTS = STORM_HOURS * 4
# A storm only gets a button when Weill Hall has readings for this much of its window
STORM_COVERAGE = 0.8

PUBLISHED = (
    (
        "Rainwater (Davis)",
        "Yearly average from the closest rain chemistry station",
        10,
        "about 10 µS/cm",
    ),
    ("Tap water, Orinda plant", "EBMUD, Jan to Jun 2025", 75, "75 µS/cm"),
    ("Tap water, Sobrante plant", "EBMUD, Jan to Jun 2025", 290, "290 µS/cm"),
)
LATEST_CONDUCTIVITY = (
    ("Creek, Botanical Garden", "Top of the South Fork", "botanical_garden"),
    ("Creek, Weill Hall", "Bottom of the South Fork", "south_fork_3"),
    ("Creek, Wickson Footbridge", "Bottom of the North Fork", "scnf010"),
)


def pct(x, places=2):
    """A position as a CSS percentage, like the charts' 4.22%."""
    return f"{x * 100:.{places}f}%"


def px(x):
    """A width in pixels, written the shortest way: 65px, 8.666666666666666px."""
    return f"{int(x)}px" if float(x).is_integer() else f"{x!r}px"


def path(points):
    """An SVG path through [(x, y)], or '' with no points."""
    return " ".join(f"{'M' if i == 0 else 'L'}{x:.1f} {y:.1f}" for i, (x, y) in enumerate(points))


def grid(values, y_of):
    return " ".join(f"M0 {y_of(v):.1f} H1000" for v in values)


class Pages:
    """Builds the three pages from the store. Slow parts are kept for a day, a month or a year."""

    def __init__(self, readings, inventory, cutoff_mm=None, clock=time.time):
        from strawberrywatch.creek_explorer.data import real_rain_mm

        self.readings = readings
        self.inventory = inventory
        self.cutoff = real_rain_mm() if cutoff_mm is None else cutoff_mm
        self.clock = clock
        self._kept = {}

    # Keeping results

    def kept(self, name, key, build):
        """build()'s result, worked out again only when key changes."""
        old = self._kept.get(name)
        if old is not None and old[0] == key:
            return old[1]
        value = build()
        self._kept[name] = (key, value)
        return value

    def now(self):
        return pd.Timestamp(self.clock(), unit="s", tz="UTC")

    def page(self, name):
        """One page's values, worked out once per finished ingest."""
        build = {"today": self.today, "water_chemistry": self.water_chemistry, "about": self.about}
        return self.kept(name, (self.readings.last_update(), self._day()), build[name])

    def _day(self):
        return nb.local(self.now()).date()

    # Shared pieces

    def recent(self, now):
        """{store id: {variable: series}} of each site's readings within staleness_hours."""
        since = now - pd.Timedelta(hours=self.inventory.staleness_hours)
        return {s.store_id: self.readings.good(s.store_id, since, now) for s in st.SITES}

    def newest(self, series, now):
        return nb.latest(series, now, self.inventory.staleness_hours)

    def rain_recent(self, now):
        return self.readings.rain(now - pd.Timedelta(days=RECENT_DAYS), now)

    def rain_record(self):
        """Every saved rain reading, kept for a day."""
        return self.kept("rain_record", self._day(), lambda: self.readings.rain(None, self.now()))

    def real_storms(self, rain):
        return nb.real(nb.storms(rain), self.cutoff)

    # Today

    def today(self):
        now = self.now()
        today = nb.local(now).date()
        stale = self.inventory.staleness_hours
        recent = self.recent(now)
        reporting = [s for s in st.SITES if any(len(v) for v in recent[s.store_id].values())]
        temperatures = []
        for site in st.SITES:
            newest = self.newest(recent[site.store_id]["temperature"], now)
            if newest:
                temperatures.append((site.short, newest[1]))

        rain = self.rain_recent(now)
        all_storms = nb.storms(rain)
        real_storms = nb.real(all_storms, self.cutoff)
        if not real_storms:
            real_storms = self.real_storms(self.rain_record())
        raining = rain[(rain.index > now - HOUR) & (rain.index <= now)].sum() > 0
        current = all_storms[-1] if raining and all_storms else None
        last_real = real_storms[-1] if real_storms else None
        days = None
        if last_real is not None:
            days = (today - nb.local(last_real.end).date()).days

        rain_text = w.rain_part(
            raining,
            days,
            last_real.total if last_real else 0,
            nb.local(last_real.end).date() if last_real else None,
        )
        creek_text = None
        storm = current if raining else last_real
        if storm is not None and (raining or days <= 6):
            depth = self.readings.series(
                st.WEILL_HALL.store_id, "depth", storm.start - 6 * HOUR, now
            )
            newest = nb.latest(depth, now, stale)
            pre = nb.middle(nb.before(depth, storm.start).to_numpy())
            up = nb.rising(depth[depth.index <= now])
            if newest and (up or pre is not None):
                name = w.storm_name(rain_text, nb.local(storm.start))
                creek_text = w.creek_part(up, newest[1] - (pre or 0), name)

        summary = w.summary(
            rain_text, creek_text, w.water_range(temperatures), w.sensors_part(len(reporting))
        )
        shown = current if raining else last_real
        last_rain = w.last_rain_box(
            raining,
            days,
            shown.total if shown else 0,
            nb.local(shown.start).date() if shown else None,
            today,
        )
        since_oct = rain[rain.index >= nb.midnight(nb.rain_year_start(today))].sum()
        usual = self.kept("usual", today, lambda: nb.usual_by_now(self.rain_record(), today))
        updated = self.readings.last_update()
        return {
            "updated": w.last_updated(
                None if updated is None else nb.local(pd.Timestamp(updated, unit="s", tz="UTC"))
            ),
            "summary": summary,
            "last_rain": last_rain,
            "rain_since": w.rain_since(since_oct),
            "usual": w.usual_rain(usual),
            "temperature": w.temperature_box(temperatures),
            "week": self.week(now, today, rain, real_storms),
            "year": self.year(now, today, recent),
        }

    def week(self, now, today, rain, real_storms):
        # Rain comes in hourly bars, so the chart ends on the hour
        now = now.floor("h")
        start = nb.midnight(today - timedelta(days=6))
        span = now - start

        def x(t):
            return (t - start) / span

        hourly = rain[(rain.index >= start) & (rain.index <= now)]
        hourly = hourly.groupby(hourly.index.floor("h")).sum()
        hourly = hourly[hourly > 0]
        top = max(4, math.ceil(hourly.max())) if len(hourly) else 4
        bars = [
            {
                "left": pct(x(hour)),
                "width": pct(HOUR / span),
                "height": pct(mm / top, 1),
                "title": w.rain_bar_title(nb.local(hour), mm),
            }
            for hour, mm in hourly.items()
        ]

        site, depth, before_window = None, None, None
        for candidate in st.DEPTH_SITES:
            series = self.readings.series(candidate.store_id, "depth", start - 6 * HOUR, now)
            if len(series[series.index >= start]):
                site, before_window = candidate, series
                depth = series[series.index >= start]
                break

        low, high = 5, 30
        if depth is not None:
            if depth.max() > 30:
                high = 10 * math.ceil(depth.max() / 10)
            if depth.min() < 5:
                low = 0

        def y(v):
            return (high - v) / (high - low) * 300

        storms = sorted((s for s in real_storms if start <= s.start <= now), key=lambda s: -s.total)
        out = {
            "title": f"Water depth at {(site or st.WEILL_HALL).name}, cm",
            "rain_top": f"{top} mm",
            "bars": bars,
            "labels": [
                {"text": str(v), "top": pct((high - v) / (high - low))}
                for v in range(10, high + 1, 10)
                if v > low
            ],
            "grid": grid([v for v in range(low + 5, high, 5) if v % 5 == 0], y),
            "midnights": " ".join(
                f"M{x(nb.midnight(today - timedelta(days=6 - k))) * 1000:.1f} 0 V300"
                for k in range(1, 7)
            ),
            "line": "",
            "ticks": [
                {"text": w.day_tick(day), "left": pct(x(nb.midnight(day)))}
                for day in (today - timedelta(days=6 - k) for k in range(7))
            ],
            "peak": None,
        }
        if depth is not None:
            out["line"] = " ".join(
                path([(x(t) * 1000, y(v)) for t, v in part.items()]) for part in nb.segments(depth)
            )

        rain_words = w.week_rain([(s.total, nb.local(s.start)) for s in storms], today)
        short = site.short if site else None
        if storms and depth is not None:
            big = storms[0]
            later = [s.start for s in real_storms if s.start > big.start]
            until = later[0] if later else now
            pre = nb.middle(nb.before(before_window, big.start).to_numpy())
            after = depth[(depth.index >= big.start) & (depth.index <= until)]
            up = nb.rising(depth)
            peak_value = peak_time = None
            hours_back = None
            if len(after):
                peak_time, peak_value = after.idxmax(), float(after.max())
                out["peak"] = {
                    "text": f"Peak {w.whole(peak_value)} cm",
                    "left": pct(x(peak_time)),
                    "top": pct(y(peak_value) / 300),
                }
                if pre is not None:
                    later_depth = depth[depth.index > peak_time]
                    back = later_depth[(later_depth - pre).abs() <= 2]
                    if len(back):
                        hours_back = (back.index[0] - peak_time) / HOUR
            ending = w.week_ending(up, hours_back)
            out["sentence"] = w.week_sentence(
                rain_words, short, pre, peak_value if pre is not None else None, ending, None
            )
            out["alt"] = w.week_alt(
                site.name,
                big.total,
                nb.local(big.start),
                pre,
                peak_value,
                float(depth.iloc[-1]),
                up,
                None,
            )
        elif storms:
            out["sentence"] = rain_words
            out["alt"] = w.week_alt(
                st.WEILL_HALL.name,
                storms[0].total,
                nb.local(storms[0].start),
                None,
                None,
                None,
                False,
                None,
            )
        else:
            middle = nb.middle(depth.to_numpy()) if depth is not None else None
            out["sentence"] = w.week_sentence(None, short, None, None, None, middle)
            out["alt"] = w.week_alt(
                (site or st.WEILL_HALL).name, None, None, None, None, None, False, middle
            )
        return out

    def year(self, now, today, recent):
        """This time of year, at the Wickson Footbridge."""
        band, months = self.kept("year", today, lambda: self._year_parts(today))
        newest = self.newest(recent[st.WICKSON.store_id]["temperature"], now)
        today_value = newest[1] if newest else None
        values = [*band.low.values(), *band.high.values(), *months.values(), today_value]
        low, high = nb.axis_with_margin(values)

        def y(v):
            return (high - v) / (high - low) * 300

        steps = [v for v in range(int(low) + 1, int(high)) if v % 5 == 0]
        polygons = []
        run = []
        for month in [*range(12), None]:
            if month is not None and month in band.low:
                run.append(month)
                continue
            if run:
                top = [(nb.month_middle(m) * 1000, y(band.high[m])) for m in run]
                bottom = [(nb.month_middle(m) * 1000, y(band.low[m])) for m in reversed(run)]
                polygons.append(path(top + bottom) + " Z")
            run = []

        lines, run = [], []
        for month in range(today.month - 1):
            if month in months:
                run.append((nb.month_middle(month) * 1000, y(months[month])))
            elif run:
                lines.append(run)
                run = []
        dot = None
        if today_value is not None:
            here = nb.year_position(today)
            if run and today.month - 2 in months:
                run.append((here * 1000, y(today_value)))
            dot = {
                "left": pct(here),
                "top": pct(y(today_value) / 300),
                "text": w.today_label(today_value),
            }
        if run:
            lines.append(run)

        coolest = warmest = None
        if band.middle:
            ordered = sorted(band.middle)
            coolest_month = min(ordered, key=lambda m: band.middle[m])
            warmest_month = max(ordered, key=lambda m: (band.middle[m], -m))
            coolest = (coolest_month, band.middle[coolest_month])
            warmest = (warmest_month, band.middle[warmest_month])
        summer = None
        if all(m in months and m in band.middle for m in (5, 6, 7)):
            if all(months[m] > band.middle[m] for m in (5, 6, 7)):
                summer = "warmer"
            elif all(months[m] < band.middle[m] for m in (5, 6, 7)):
                summer = "cooler"
        return {
            "legend": w.band_legend(band.first, band.last) if band.first else None,
            "year": str(today.year),
            "labels": [{"text": f"{v} °C", "top": pct((high - v) / (high - low))} for v in steps],
            "grid": grid(steps, y),
            "band": " ".join(polygons),
            "line": " ".join(path(part) for part in lines),
            "dot": dot,
            "alt": w.year_alt(
                coolest, warmest, today.year if months else None, summer, today_value
            ),
        }

    def _year_parts(self, today):
        temperature = self.readings.series(
            st.WICKSON.store_id, "temperature", None, nb.midnight(today)
        )
        band = nb.past_years_band(temperature, today.year)
        months = nb.monthly_middles(temperature, today.year, today.month - 1)
        return band, months

    # Water chemistry

    def water_chemistry(self):
        now = self.now()
        today = nb.local(now).date()
        recent = self.recent(now)
        creek = []
        for name, note, site in LATEST_CONDUCTIVITY:
            newest = self.newest(recent[site]["conductivity"], now)
            creek.append((name, note, w.whole(newest[1]) if newest else None))
        values = [v for _, _, v in creek if v is not None]
        top = 600 if not values or max(values) <= 600 else 100 * math.ceil(max(values) / 100)
        rows = [
            {
                "name": name,
                "note": note,
                "color": "orange",
                "width": px(max(3, value / top * 520)),
                "text": text,
            }
            for name, note, value, text in PUBLISHED
        ]
        rows += [
            {
                "name": name,
                "note": note,
                "color": "blue",
                "width": None if value is None else px(max(3, value / top * 520)),
                "text": None if value is None else w.conductivity(value),
            }
            for name, note, value in creek
        ]
        return {
            "rows": rows,
            "alt": w.conductivity_alt([(r["name"], r["text"]) for r in rows]),
            "monthly": self.kept("monthly", (today.year, today.month), lambda: self.monthly(now)),
            "downhill": self.kept(
                "downhill", self._dry_year(today), lambda: self.downhill(self._dry_year(today))
            ),
            "storms": self.storm_views(now),
        }

    def monthly(self, now):
        """Each month's typical conductivity at the Wickson Footbridge over the whole record."""
        today = nb.local(now).date()
        month_start = nb.midnight(date(today.year, today.month, 1))
        series = self.readings.series(st.WICKSON.store_id, "conductivity", None, month_start)
        values = {}
        if len(series):
            months = series.index.tz_convert(nb.PACIFIC).month
            for month in range(12):
                part = series[months == month + 1]
                if len(part):
                    values[month] = nb.middle_to_five(part.to_numpy())
        low, high = nb.widen(values.values(), 400, 700)

        def y(v):
            return (high - v) / (high - low) * 300

        lines, run = [], []
        for month in range(12):
            if month in values:
                run.append((nb.month_middle(month) * 1000, y(values[month])))
            elif run:
                lines.append(run)
                run = []
        if run:
            lines.append(run)
        detail = None
        if len(series):
            first = nb.local(series.index[0])
            last = month_start - pd.Timedelta(days=1)
            others = any(
                self.readings.has_arrivals_before(s.store_id, now - pd.Timedelta(days=3 * 365))
                for s in st.SITES
                if s is not st.WICKSON
            )
            detail = w.monthly_detail(
                (first.month - 1, first.year), (last.month - 1, last.year), others
            )
        return {
            "labels": [
                {"text": str(v), "top": pct((high - v) / (high - low))}
                for v in range(int(low), int(high) + 1, 100)
            ],
            "grid": grid(range(int(low) + 100, int(high), 100), y),
            "line": " ".join(path(part) for part in lines),
            "dots": [
                {
                    "left": pct(nb.month_middle(m)),
                    "top": pct(y(v) / 300),
                    "title": w.month_dot_title(m, v),
                }
                for m, v in sorted(values.items())
            ],
            "alt": w.monthly_alt(values),
            "detail": detail,
        }

    @staticmethod
    def _dry_year(today):
        """The most recent year whose Oct 31 has passed."""
        return today.year if today.month >= 11 else today.year - 1

    def downhill(self, year):
        """Dry-weather conductivity at each site from Sep 1 to Oct 31, skipping 3 days after any rain."""
        start, end = nb.midnight(date(year, 9, 1)), nb.midnight(date(year, 11, 1))
        rain = self.readings.rain(start - pd.Timedelta(days=10), end)
        skips = [(s.start, s.end + pd.Timedelta(days=3)) for s in self.real_storms(rain)]
        values = {}
        for site in st.SITES:
            series = self.readings.series(site.store_id, "conductivity", start, end)
            series = series[series.index < end]
            for a, b in skips:
                series = series[(series.index < a) | (series.index > b)]
            days = series.index.tz_convert(nb.PACIFIC).normalize().nunique()
            values[site.store_id] = nb.middle_to_five(series.to_numpy()) if days >= 7 else None

        shown = [v for v in values.values() if v is not None]
        top = 600 if not shown or max(shown) <= 600 else 100 * math.ceil(max(shown) / 100)
        groups = []
        for group in st.GROUPS:
            groups.append(
                {
                    "name": group,
                    "rows": [
                        {
                            "name": s.name,
                            "value": values[s.store_id],
                            "width": None
                            if values[s.store_id] is None
                            else f"{round(values[s.store_id] / top * 520)}px",
                        }
                        for s in st.in_group(group)
                    ],
                }
            )
        return {
            "sentences": self._downhill_sentences(values, year),
            "groups": groups,
            "alt": w.downhill_alt(
                [
                    (
                        g["name"],
                        [(r["name"], r["value"]) for r in g["rows"] if r["value"] is not None],
                    )
                    for g in groups
                ]
            ),
            "detail": w.downhill_detail(year),
        }

    def _downhill_sentences(self, values, year):
        """The paragraph above the downhill chart. Each sentence stays only while the numbers back it up."""
        south = [
            values[s.store_id] for s in st.in_group(st.SOUTH_FORK) if values[s.store_id] is not None
        ]
        north = [
            values[s.store_id] for s in st.in_group(st.NORTH_FORK) if values[s.store_id] is not None
        ]
        kept = []
        up = (
            len(south) >= 2
            and len(north) >= 2
            and all(
                a <= b + 10 for fork in (south, north) for a, b in zip(fork, fork[1:], strict=False)
            )
        )
        higher = bool(south and north) and min(north) > max(south)
        weill, wickson, oxford = values["south_fork_3"], values["scnf010"], values["oxford"]
        mixes = None not in (weill, wickson, oxford) and min(weill, wickson) <= oxford <= max(
            weill, wickson
        )
        for holds, sentence in (
            (up, w.DOWNHILL_UP),
            (higher, w.DOWNHILL_NORTH),
            (mixes, w.DOWNHILL_MIX),
        ):
            if holds:
                kept.append(sentence)
            else:
                logger.info(
                    "Dry-weather numbers for %s don't back up: %s Left it out.", year, sentence
                )
        return " ".join(kept)

    def storm_views(self, now):
        """Up to three recent storms with Weill Hall readings, newest first, each ready to draw."""
        rain = self.rain_recent(now)
        real_storms = self.real_storms(rain)
        views = []
        for i in range(len(real_storms) - 1, -1, -1):
            storm = real_storms[i]
            first = nb.local(storm.start - 3 * HOUR)
            start = pd.Timestamp(
                datetime(first.year, first.month, first.day, first.hour // 6 * 6), tz=nb.PACIFIC
            )
            end = start + pd.Timedelta(hours=STORM_HOURS)
            if end > now:
                continue
            following = real_storms[i + 1].start if i + 1 < len(real_storms) else None
            reach = start + pd.Timedelta(days=9)
            if following is not None:
                reach = min(reach, following)
            series = self.readings.series(
                st.WEILL_HALL.store_id, "conductivity", storm.start - 6 * HOUR, max(end, reach)
            )
            inside = series[(series.index >= start) & (series.index < end)]
            if (
                len({int((t - start) / nb.QUARTER) for t in inside.index})
                < STORM_COVERAGE * STORM_SLOTS
            ):
                continue
            views.append(self.storm_view(storm, start, end, series, rain, following))
            if len(views) == 3:
                break
        for i, view in enumerate(views):
            view["selected"] = i == 0
        return views

    def storm_view(self, storm, start, end, series, rain, following):
        span = pd.Timedelta(minutes=15 * (STORM_SLOTS - 1))

        def x(t):
            return (t - start) / span

        quarters = rain[(rain.index >= start) & (rain.index < end)]
        quarters = quarters.groupby(quarters.index.floor("15min")).sum()
        quarters = quarters[quarters > 0]
        top = max(3, math.ceil(quarters.max())) if len(quarters) else 3
        slot = 1000 / STORM_SLOTS
        bars = " ".join(
            f"M{i * slot + 0.5:.1f} 64 V{64 - mm / top * 60:.1f} H{(i + 1) * slot - 0.5:.1f} V64 Z"
            for i, mm in ((int((t - start) / nb.QUARTER), mm) for t, mm in quarters.items())
        )

        before = nb.middle(nb.before(series, storm.start).to_numpy())
        inside = series[(series.index >= start) & (series.index < end)]
        low, high = 150, 550
        low, high = nb.widen(
            [*inside.to_numpy(), *([before] if before is not None else [])], low, high
        )

        def y(v):
            return 5 + (high - v) / (high - low) * 250

        label = w.storm_label(nb.local(storm.start))
        view = {
            "label": label,
            "rain_top": f"{top} mm",
            "bars": bars,
            "labels": [
                {"text": str(v), "top": f"{y(v) - 8:g}px"}
                for v in range(int(low), int(high) + 1, 100)
            ],
            "grid": grid(range(int(low) + 50, int(high), 100), y),
            "line": " ".join(
                path([(x(t) * 1000, y(v)) for t, v in part.items()]) for part in nb.segments(inside)
            ),
            "ticks": [
                {
                    "text": w.storm_tick(nb.local(start + pd.Timedelta(hours=6 * k))),
                    "left": "0%" if k == 0 else f"{x(start + pd.Timedelta(hours=6 * k)) * 100!r}%",
                    "first": k == 0,
                }
                for k in range(6)
            ],
            "before": None,
            "low": None,
            "numbers": None,
            "alt": None,
        }
        during = inside[inside.index >= storm.start]
        if before is None or during.empty:
            view["alt"] = f"{label}: conductivity at Weill Hall."
            return view
        b = w.whole(before)
        low_time, low_value = during.idxmin(), float(during.min())
        view["before"] = {"y": f"{y(b):.1f}", "top": f"{y(b) / 260 * 100!r}%"}
        view["low"] = {
            "left": f"{x(low_time) * 100!r}%",
            "top": f"{y(low_value) / 260 * 100!r}%",
            "text": w.conductivity(low_value),
        }
        week_on = low_time + pd.Timedelta(days=7)
        until = min(week_on, following) if following is not None else week_on
        back = nb.back_to(series, low_time, 0.9 * b, until)
        if back is not None:
            back_text = w.back_near((back - low_time) / HOUR)
        elif following is not None and following < week_on:
            back_text = w.back_near(None, "rain")
        else:
            back_text = w.back_near(None, "week")
        view["numbers"] = [
            ("Before the storm", w.conductivity(b)),
            ("Lowest reading", w.conductivity(low_value)),
            ("Drop", w.drop(b, w.whole(low_value))),
            ("Back near its starting level", back_text),
        ]
        view["alt"] = w.storm_alt(label, b, low_value, back is not None)
        return view

    # About

    def about(self):
        now = self.now()
        today = nb.local(now).date()
        days = [today - timedelta(days=7 - k) for k in range(7)]
        start, end = nb.midnight(days[0]), nb.midnight(today)
        groups = []
        for group in st.GROUPS:
            rows = []
            for site in st.in_group(group):
                arrived = self.readings.arrived(site.store_id, start, end)
                bars, shares = [], []
                for day in days:
                    slots = nb.slots_in(day)
                    count = nb.slots_filled(arrived, day)
                    share = count / slots
                    shares.append(share)
                    bars.append(
                        {
                            "height": f"{max(4, round(share * 24))}px" if count else None,
                            "title": w.bar_title(day, count, slots),
                        }
                    )
                rows.append(
                    {
                        "name": site.name,
                        "measures": self._measures(site, start, end),
                        "since": self._since(site, now),
                        "bars": bars,
                        "alt": w.bars_alt(sum(1 for s in shares if s < 1)),
                        "received": f"{w.whole(sum(shares) / 7 * 100)}%",
                    }
                )
            groups.append({"name": group, "rows": rows})
        return {"groups": groups}

    def _measures(self, site, start, end):
        if site.store_id in st.BALANCE:
            returned = self.readings.returned(site.store_id, start, end)
            order = ("temperature", "conductivity", "depth")
            return w.measures([v for v in order if v in returned])
        row = self.inventory.grid.get(site.store_id) or {}
        variables = []
        if row.get("ctd") == "yes":
            variables += ["temperature", "conductivity", "depth"]
        if row.get("do") == "yes":
            variables.append("dissolved_oxygen")
        if row.get("ph") == "yes":
            variables.append("ph")
        return w.measures(variables)

    def _since(self, site, now):
        if site.store_id in st.BALANCE:
            first = self.kept(
                f"first:{site.store_id}",
                nb.local(now).date(),
                lambda: self.readings.first_arrival(site.store_id),
            )
            return w.since(nb.local(first).date()) if first is not None else ""
        installs = [
            s.install
            for s in self.inventory.sites[site.store_id].sensors.values()
            if s.install is not None
        ]
        return w.since(min(installs)) if installs else ""
