"""What the models call normal, refitted each Pacific midnight, and the conductivity floor for a probe out of water."""

import numpy as np
import pandas as pd
import pytest

from strawberrywatch import inventory as inv
from strawberrywatch import paths
from strawberrywatch.models import Water_Strider as wsm
from strawberrywatch.serving import detector_class
from strawberrywatch.support_modules import qc_tests as qc
from strawberrywatch.support_modules.settling_pool import flag_one
from strawberrywatch.watch import baseline
from strawberrywatch.watch import store as st

COND, TEMP = "Meter_Hydros21_Cond", "Meter_Hydros21_Temp"
END = pd.Timestamp("2026-11-29 08:00", tz="UTC")  # Pacific midnight


def _table(values, column=COND, end=END):
    index = pd.date_range(end=end - pd.Timedelta(minutes=15), periods=len(values), freq="15min")
    return pd.DataFrame({column: values}, index=index)


@pytest.fixture(scope="module")
def dusk():
    return detector_class("dusk_crayfish").load(paths.model_dir("dusk_crayfish"))


@pytest.fixture(scope="module")
def strider():
    return detector_class("water_strider").load(paths.model_dir("water_strider"))


def test_the_usual_level_is_the_median_and_spread_of_the_last_14_days(dusk):
    # a day of 5,000s, then 14 days (1,344 readings) of 400s and 600s
    values = np.r_[np.full(96, 5000.0), np.tile([400.0, 600.0], 672)]
    fitted = dusk.refit_daily({"north_fork_0": _table(values)}, END)
    assert fitted["north_fork_0"] == [500.0, 200.0]


def test_a_site_with_under_two_days_of_readings_keeps_its_calibrated_level(dusk):
    assert dusk.refit_daily({"north_fork_0": _table(np.full(191, 400.0))}, END) == {}


def test_conductivity_under_the_floor_is_left_out_of_the_fit():
    tables = {"south_fork_2": _table(np.r_[np.full(3, 500.0), [0.2, 9.9]])}
    kept = baseline.above_floor(tables, 10)["south_fork_2"][COND]
    assert kept.notna().tolist() == [True, True, True, False, False]
    assert baseline.above_floor(tables, None) is tables


def test_its_fitted_once_a_day_from_the_days_before_pacific_midnight(tmp_path):
    store = st.Store(tmp_path / "s")
    asked = []

    def read(start, end):
        asked.append((start, end))
        return {}

    def fit(tables, end):
        return {"made": str(end)}

    # 29 Nov 2026, 10 am and 11 pm Pacific, then 1 am the next day
    morning = pd.Timestamp("2026-11-29 18:00", tz="UTC").timestamp()
    assert baseline.daily(store, morning, "m", read, fit) == {"made": str(END)}
    baseline.daily(store, morning + 13 * 3600, "m", read, fit)
    assert asked == [(END - pd.Timedelta(days=15), END)]
    baseline.daily(store, morning + 15 * 3600, "m", read, fit)
    assert len(asked) == 2 and asked[1][1] == END + pd.Timedelta(days=1)
    # each model keeps its own
    baseline.daily(store, morning + 15 * 3600, "other", read, fit)
    assert len(asked) == 3


def test_dusk_crayfish_judges_the_level_against_the_daily_fit(dusk):
    calibrated = dusk.checkpoint.detection_metadata()
    mean, scale = dusk._normalization["conductivity"]
    dusk.use_daily({"north_fork_0": [250.0, 60.0], "south_fork_1": [700.0, 1.0]})
    try:
        meta = dusk._metadata()
    finally:
        dusk.use_daily(None)
    assert meta["cond_median"]["north_fork_0"] == pytest.approx((250.0 - mean) / scale)
    assert meta["cond_iqr"]["north_fork_0"] == pytest.approx(60.0 / scale)
    # no spread goes under the calibrated one, and a site left out keeps its level
    assert meta["cond_iqr"]["south_fork_1"] == calibrated["cond_iqr"]["south_fork_1"]
    assert meta["cond_median"]["south_fork_2"] == calibrated["cond_median"]["south_fork_2"]
    assert dusk._metadata() == calibrated


def _cycle(days, amplitude):
    """Water temperature with a daily swing, on the 15 minute grid up to END."""
    index = pd.date_range(end=END - pd.Timedelta(minutes=15), periods=days * 96, freq="15min")
    hours = index.tz_convert("America/Los_Angeles").hour + index.minute / 60
    return pd.DataFrame({TEMP: 14.0 + amplitude * np.sin(2 * np.pi * hours / 24)}, index=index)


def test_water_strider_refits_each_profile_from_the_last_14_days(strider):
    key = "south_fork_1.temperature"
    tables = {"south_fork_1": _cycle(15, 2.0)}
    fitted = strider.refit_daily(tables, END)
    values = wsm.on_grid(tables["south_fork_1"][TEMP])
    above = values.to_numpy() - wsm.level(values.to_numpy(), strider.params)
    keep = values.index >= END - pd.Timedelta(days=14)
    _, latest = wsm.rolling_profiles(values.index[keep], above[keep], strider.params)
    assert fitted[key] == [round(float(v), 4) for v in latest]
    # seen on two days, it keeps the stored profile
    assert key not in strider.refit_daily({"south_fork_1": _cycle(2, 2.0)}, END)


def test_water_strider_scores_against_the_daily_profile(strider):
    key = "south_fork_1.temperature"
    tables = {"south_fork_1": _cycle(15, 0.5)}

    def shift():
        rows = strider.scores(tables)
        return max(r.score for r in rows if r.variable == "temperature" and r.rule == "cusum_shift")

    stored = shift()
    strider.use_daily(strider.refit_daily(tables, END))
    try:
        refitted = shift()
    finally:
        strider.use_daily(None)
    assert strider.daily_profiles == {}
    # a profile from this water's own swing leaves less for the shift test to add up
    assert refitted < stored
    assert key in strider.calibration["sensors"]


def test_conductivity_from_a_probe_in_air_fails():
    inventory = inv.load()
    stamps = pd.date_range("2026-11-20", periods=4, freq="15min", tz="UTC")
    _, tests = flag_one([0.2, 9.9, 60.0, 650.0], stamps, "south_fork_2", "conductivity", inventory)
    assert list(tests["gross_range"][:2]) == [qc.FAIL, qc.FAIL]
    assert qc.FAIL not in tests["gross_range"][2:]


def test_new_files_are_fitted_again_the_same_day(tmp_path):
    store = st.Store(tmp_path / "s")
    asked = []

    def read(start, end):
        asked.append(start)
        return {}

    morning = pd.Timestamp("2026-11-29 18:00", tz="UTC").timestamp()
    baseline.daily(store, morning, "m", read, lambda t, e: {}, {"a.json": "1"})
    baseline.daily(store, morning + 900, "m", read, lambda t, e: {}, {"a.json": "1"})
    baseline.daily(store, morning + 1800, "m", read, lambda t, e: {}, {"a.json": "2"})
    assert len(asked) == 2
    # the read reaches back a day further than the fit
    baseline.daily(store, morning, "n", read, lambda t, e: {}, days=30)
    assert asked[-1] == END - pd.Timedelta(days=31)


def test_the_checkpoint_says_whether_to_refit_and_raise_the_level_line_in_rain(dusk):
    from strawberrywatch.serving import checkpoint as ck

    shipped = dusk.checkpoint
    assert shipped.daily_refit == {"days": 14, "min_readings": 192}
    assert shipped.level_line_in_rain and dusk.refits_daily and dusk.refit_days == 14
    blob = shipped.as_dict()
    assert blob["format_version"] == 2 and blob["level_line_in_rain"] is True
    again = ck._from_blob(blob, "w.pt", "again")
    assert again.daily_refit == shipped.daily_refit and again.level_line_in_rain
    # a sidecar from before the settings keeps its calibrated level and a flat line
    older = {k: v for k, v in blob.items() if k not in ("daily_refit", "level_line_in_rain")}
    older = ck._from_blob({**older, "format_version": 1}, "w.pt", "older")
    assert not older.daily_refit and not older.detection_metadata()["level_line_in_rain"]


def test_rain_raises_the_level_line_only_when_the_checkpoint_asks(dusk):
    stamps = pd.date_range("2026-11-18", periods=3 * 96, freq="15min", tz="UTC")
    table = pd.DataFrame({COND: 500.0, "Meter_Hydros21_Depth": 200.0, TEMP: 14.0}, index=stamps)
    rain = np.zeros(len(stamps))
    rain[150:160] = 2.0
    weather = pd.DataFrame(
        {"rain_nbm_mm": rain, "air_temp_c": 12.0, "shortwave_radiation": 0.0}, index=stamps
    )
    tables = {site: table for site in dusk.sites}

    def lines():
        rows = dusk.scores(tables, weather)
        return {round(r.threshold, 6) for r in rows if r.rule == "level_shift"}

    dusk.rain_params = {"rain_threshold_multiplier": 2.0}
    try:
        raised = lines()
        dusk.checkpoint.level_line_in_rain = False
        flat = lines()
    finally:
        dusk.checkpoint.level_line_in_rain = True
        dusk.rain_params = None
    assert flat == {4.0}
    assert min(raised) == 4.0 and max(raised) == 8.0


def test_water_strider_refits_when_its_calibration_asks_and_refuses_a_newer_format(
    strider, tmp_path
):
    import json

    from strawberrywatch.serving.checkpoint import CheckpointError

    assert strider.refits_daily and strider.refit_days == 14
    older = {k: v for k, v in strider.calibration.items() if k != "daily_profile"}
    assert not detector_class("water_strider")(older).refits_daily
    (tmp_path / "water_strider_calibration.json").write_text(
        json.dumps({**strider.calibration, "format_version": 3})
    )
    with pytest.raises(CheckpointError, match="newer StrawberryWatch"):
        detector_class("water_strider").load(tmp_path)
