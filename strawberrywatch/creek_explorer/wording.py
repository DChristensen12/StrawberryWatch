"""Every sentence on the pages that changes with the data. Each takes plain values and returns finished text."""

from __future__ import annotations

import math

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")

PROVISIONAL = "Provisional data, may change after review"


# Numbers and dates. Written out by hand, since strftime follows the server's locale.


def whole(x):
    """x rounded to a whole number, halves going up. 0.5 cm reads as 1, not 0."""
    return math.floor(x + 0.5)


def nearest_five(x):
    """x rounded to the nearest 5, halves going up."""
    return 5 * math.floor(x / 5 + 0.5)


def one_decimal(x):
    """x with one decimal, halves going up. 8.75 hours reads as 8.8."""
    return f"{math.floor(x * 10 + 0.5) / 10:.1f}"


def temperature(x):
    return f"{one_decimal(x)} °C"


def conductivity(x):
    return f"{whole(x)} µS/cm"


def weekday(day):
    """Saturday."""
    return DAY_NAMES[day.weekday()]


def short_date(day):
    """Sat, Nov 7."""
    return f"{DAYS[day.weekday()]}, {MONTHS[day.month - 1]} {day.day}"


def month_day(day):
    """Nov 7."""
    return f"{MONTHS[day.month - 1]} {day.day}"


def date_with_year(day):
    """Nov 7, 2026."""
    return f"{MONTHS[day.month - 1]} {day.day}, {day.year}"


def clock_time(when):
    """4:15 PM, no leading zero."""
    hour = when.hour % 12 or 12
    return f"{hour}:{when.minute:02d} {'AM' if when.hour < 12 else 'PM'}"


def last_updated(when):
    """The line above the heading on Today. when is local time, or None before the first ingest."""
    if when is None:
        return PROVISIONAL
    return f"Last updated {short_date(when)}, {when.year}, {clock_time(when)} · {PROVISIONAL}"


# Today, the summary sentence


def rain_part(raining, days, total_mm, ended):
    """Part A. days counts from the day the last real-rain storm ended, None when there's never been one."""
    if raining:
        return "It's raining."
    if days is None:
        return "A quiet year on the creek."
    if days == 0:
        return f"It rained {whole(total_mm)} mm today."
    if days == 1:
        return f"It rained {whole(total_mm)} mm yesterday."
    if days == 2:
        return f"No rain since {weekday(ended)}."
    if days <= 6:
        return f"No rain for {days} days."
    if days <= 29:
        return f"A quiet week on the creek. No rain for {days} days."
    if days <= 364:
        return f"A quiet month on the creek. No real rain since {month_day(ended)}."
    return f"A quiet year on the creek. No real rain since {date_with_year(ended)}."


def storm_name(rain_text, started):
    """How Part B and the week sentence name the storm: "the rain" or "Saturday's storm"."""
    if rain_text.startswith(("It's raining", "It rained")):
        return "the rain"
    return f"{weekday(started)}'s storm"


def creek_part(rising, above_cm, storm):
    """Part B, from how far the latest depth at Weill Hall is above the pre-storm depth."""
    if rising:
        return "The creek is rising"
    if above_cm > 3:
        return f"The creek is still higher than before {storm}"
    if above_cm > 0.5:
        return f"The creek is nearly back to where it was before {storm}"
    return f"The creek is back to where it was before {storm}"


def water_range(temperatures):
    """{T} from [(short name, °C)] of the sites reporting temperature, or None with none."""
    if not temperatures:
        return None
    if len(temperatures) == 1:
        short, value = temperatures[0]
        return f"{temperature(value)} at {short}"
    low = one_decimal(min(v for _, v in temperatures))
    high = one_decimal(max(v for _, v in temperatures))
    return f"{low} °C" if low == high else f"{low} to {high} °C"


def sensors_part(reporting, total=10):
    """Part C."""
    if reporting >= total:
        return ""
    if reporting >= 5:
        return f"{reporting} of {total} sensors are reporting."
    if reporting >= 1:
        return "Some sensors aren't reporting right now, so this summary may be incomplete."
    return "No sensors are reporting right now."


def summary(rain, creek, water, sensors):
    """The 20 px sentence under "Strawberry Creek today", put together from its parts."""
    if creek:
        middle = f"{creek}, and the water is {water}." if water else f"{creek}."
    else:
        middle = f"The water is {water}." if water else ""
    return " ".join(part for part in (rain, middle, sensors) if part)


# Today, the three numbers


def last_rain_box(raining, days, total_mm, started, today):
    """The "Last rain" big number and small line, as a pair."""
    if raining:
        return "Raining now", f"{whole(total_mm)} mm so far"
    if days is None:
        return "None on record", ""
    if days == 0:
        return "Today", f"{whole(total_mm)} mm"
    if days == 1:
        return "Yesterday", f"{whole(total_mm)} mm"
    if days <= 364:
        when = short_date(started)
        if started.year != today.year:
            when += f", {started.year}"
        return f"{days} days ago", f"{whole(total_mm)} mm on {when}"
    return "Over a year ago", f"{whole(total_mm)} mm on {date_with_year(started)}"


def rain_since(total_mm):
    return f"{whole(total_mm)} mm"


def usual_rain(middle_mm):
    """The small line under "Rain since Oct 1", or None when the record is too short."""
    if middle_mm is None:
        return None
    rounded = nearest_five(middle_mm)
    if rounded < 5:
        return "Usually less than 5 mm by now"
    return f"Usually about {rounded} mm by now"


def temperature_box(temperatures):
    """The "Water temperature" big number and small line, from [(short name, °C)]."""
    if not temperatures:
        return "No readings", "No sensors reporting right now"
    if len(temperatures) == 1:
        short, value = temperatures[0]
        return temperature(value), f"At {short}"
    return water_range(temperatures), f"Across the {len(temperatures)} sensors reporting"


# Today, This week


def when(started, today):
    """When a storm in the last 7 days started: "early on Saturday", "this afternoon"."""
    days = (today - started.date()).days
    part = ("early", "morning", "afternoon", "evening")[started.hour // 6]
    if days == 0:
        return "early today" if part == "early" else f"this {part}"
    if days == 1:
        return "early yesterday" if part == "early" else f"yesterday {part}"
    name = weekday(started)
    return f"early on {name}" if part == "early" else f"on {name} {part}"


def back_after(hours):
    """How long after the highest point the creek was back near its starting depth."""
    if hours < 0.5:
        return "less than an hour"
    count = whole(hours)
    return "about 1 hour" if count == 1 else f"about {count} hours"


def week_ending(rising, hours_back):
    """{ending}: still rising, back near the start some hours after the peak, or still coming down."""
    if rising:
        return "is still rising."
    if hours_back is not None:
        return f"was back near its starting depth {back_after(hours_back)} after the highest point."
    return "is still coming down."


def week_rain(storms, today):
    """The rain half of the This week sentence, from [(total mm, start)] with the biggest first."""
    if not storms:
        return None
    total, started = storms[0]
    text = f"{whole(total)} mm of rain fell {when(started, today)}"
    if len(storms) == 2:
        other, other_start = storms[1]
        text += f", and {whole(other)} mm more {when(other_start, today)}"
    elif len(storms) > 2:
        rest = sum(t for t, _ in storms[1:])
        text += f", and {whole(rest)} mm more over {len(storms) - 1} other storms"
    return text + "."


def week_sentence(rain, short, rose_from, rose_to, ending, middle_depth):
    """The sentence above the This week chart. short is None when no depth site has readings."""
    if rain is None:
        if short is None:
            return "A quiet week. No rain."
        return (
            f"A quiet week. No rain, and the creek at {short} stayed around "
            f"{whole(middle_depth)} cm."
        )
    if short is None or rose_from is None:
        return rain
    return (
        f"{rain} At {short} the creek rose from {whole(rose_from)} to {whole(rose_to)} cm "
        f"and {ending}"
    )


def week_alt(site_name, total, started, rose_from, rose_to, latest, rising, middle_depth):
    """The This week chart's text alternative. total is None in a week with no real rain."""
    text = f"Rain and water depth at {site_name}, over the last 7 days."
    if total is None:
        text += " No rain fell."
        if middle_depth is not None:
            text += f" The creek stayed around {whole(middle_depth)} cm."
        return text
    early = "early on " if started.hour < 6 else "on "
    text += f" {whole(total)} mm of rain fell {early}{short_date(started)}."
    if rose_from is None:
        return text
    if rising:
        return (
            text + f" The creek has risen from {whole(rose_from)} cm to {whole(rose_to)} cm so far."
        )
    return (
        text + f" The creek rose from {whole(rose_from)} cm to {whole(rose_to)} cm, "
        f"then eased back to {whole(latest)} cm."
    )


def rain_bar_title(hour_start, mm):
    """Sat, Nov 7, 3:00 AM: 1.0 mm."""
    return f"{short_date(hour_start)}, {clock_time(hour_start)}: {one_decimal(mm)} mm"


def day_tick(day):
    """Sat 7."""
    return f"{DAYS[day.weekday()]} {day.day}"


# Today, This time of year


def band_legend(first, last):
    return f"Middle half of past years, {first} to {last}"


def today_label(value):
    return f"Today, {temperature(value)}"


def year_alt(coolest, warmest, year, summer, today_value):
    """
    The year chart's text alternative. coolest and warmest are (month index, °C) or None,
    summer is "warmer", "cooler" or None, and year is None before the first complete month.
    """
    text = "Water temperature at the Wickson Footbridge through the year."
    if coolest and warmest:
        text += (
            f" In past years it was coolest in {MONTH_NAMES[coolest[0]]}, near "
            f"{temperature(coolest[1])}, and warmest in {MONTH_NAMES[warmest[0]]}, near "
            f"{temperature(warmest[1])}."
        )
    if year is not None:
        tail = f", a little {summer} in summer" if summer else ""
        text += f" {year} has followed the same shape{tail}."
    if today_value is not None:
        text += f" Today it is {temperature(today_value)}."
    return text


# Water chemistry


def conductivity_alt(rows):
    """The first chart's text alternative, from [(name, value text or None)] in page order."""
    parts = [
        f"{name}: {text}." if text is not None else f"{name}: no reading right now."
        for name, text in rows
    ]
    return " ".join(["Conductivity of rain, tap water and the creek.", *parts])


def month_dot_title(month, value):
    """Jan: 470 µS/cm."""
    return f"{MONTHS[month]}: {conductivity(value)}"


def monthly_detail(first, last, others_have_three_years):
    """The year chart's "Show more detail" text. first and last are (month index, year)."""
    text = (
        "Each point is the middle value of all readings taken that month at the Wickson "
        f"Footbridge, from {MONTH_NAMES[first[0]]} {first[1]} to "
        f"{MONTH_NAMES[last[0]]} {last[1]}."
    )
    if not others_have_three_years:
        text += " Our other sensors show the same pattern, but they don't have 3 years of data yet."
    return text


def monthly_alt(values):
    """The year chart's text alternative, from {month index: µS/cm}. Ties go to the earlier month."""
    listed = ", ".join(f"{MONTHS[m]} {v}" for m, v in sorted(values.items()))
    text = f"Monthly conductivity at the Wickson Footbridge. {listed} µS/cm."
    if values:
        lowest = min(sorted(values), key=lambda m: values[m])
        highest = max(sorted(values), key=lambda m: (values[m], -m))
        text += f" Lowest in {MONTH_NAMES[lowest]}, highest in {MONTH_NAMES[highest]}."
    return text


DOWNHILL_UP = "When it hasn't rained for a while, conductivity goes up as the creek flows downhill."
DOWNHILL_NORTH = (
    "The North Fork starts out higher than the South Fork and stays higher the whole way down."
)
DOWNHILL_MIX = (
    "After the two forks join, their water mixes, so Oxford Street's conductivity lands "
    "between the values of the two forks."
)


def downhill_detail(year):
    return (
        f"Each bar is the middle value of readings from Sep 1 to Oct 31, {year}, skipping the "
        "3 days after any rain. University House and Oxford Street are run by Balance "
        "Hydrologics. The bars start at zero so you can compare their lengths fairly."
    )


def downhill_alt(groups):
    """The downhill chart's text alternative, from [(group, [(name, µS/cm)])]. Sites without a value are already left out."""
    parts = [
        f"{group}: " + ", ".join(f"{name} {v}" for name, v in rows)
        for group, rows in groups
        if rows
    ]
    text = "Dry-weather conductivity at each sensor, upstream first."
    if parts:
        text += " " + ". ".join(parts) + " µS/cm."
    return text


def storm_label(started):
    """The storm's button: the day the rain started."""
    return date_with_year(started)


def storm_tick(when_):
    """Sat midnight, Sat 6 AM, Sat noon or Sat 6 PM."""
    name = DAYS[when_.weekday()]
    return f"{name} " + {0: "midnight", 6: "6 AM", 12: "noon", 18: "6 PM"}[when_.hour]


def back_near(hours, reason=None):
    """The "Back near its starting level" value. reason is "rain" or "week" when it never got back."""
    if reason == "rain":
        return "Not before the next rain"
    if reason == "week":
        return "More than 7 days"
    text = one_decimal(hours)
    if text.endswith(".0"):
        text = text[:-2]
    return f"{text} h after the low"


def drop(before, low):
    return f"{whole((1 - low / before) * 100)}%"


def storm_alt(label, before, low, climbed_back):
    text = (
        f"{label}: conductivity at Weill Hall fell from {whole(before)} to {whole(low)} µS/cm "
        "during the storm"
    )
    return text + (", then climbed back." if climbed_back else ".")


# About, the sensor table


def bars_alt(missing_days):
    """The text alternative for a row's seven bars."""
    if missing_days == 0:
        return "All readings arrived on each of the last 7 full days."
    if missing_days == 1:
        return "1 of the last 7 full days was missing some readings."
    return f"{missing_days} of the last 7 full days were missing some readings."


def bar_title(day, count, slots):
    """Fri Nov 6: 96 of 96 readings."""
    return f"{DAYS[day.weekday()]} {MONTHS[day.month - 1]} {day.day}: {count} of {slots} readings"


def since(day):
    """Dec 2025."""
    return f"{MONTHS[day.month - 1]} {day.year}"


def measures(variables):
    """Temperature, conductivity, depth, dissolved oxygen, from the variable names in page order."""
    words = {
        "temperature": "temperature",
        "conductivity": "conductivity",
        "depth": "depth",
        "dissolved_oxygen": "dissolved oxygen",
        "ph": "pH",
    }
    text = ", ".join(words[v] for v in variables if v in words)
    return text[:1].upper() + text[1:]
