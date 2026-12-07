"""
Serving Crimson Parker. Same contract as water_strider.py: one JSON file, no
torch and no MCMC. The posterior was sampled when the calibration was made, and
a check is a mixture over the draws stored in it.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from strawberrywatch.models import Crimson_Parker as cpm
from strawberrywatch.models import Water_Strider as wsm
from strawberrywatch.serving.checkpoint import CheckpointError
from strawberrywatch.serving.contract import (
    DONT_FLAG,
    LEAVE_OUT,
    DetectorError,
    Finding,
    Score,
    check_leave_out,
    notice,
    utc_indexed,
)

CALIBRATION = "crimson_parker_calibration.json"
FORMAT_VERSION = 1

_cache = {}
_cache_lock = threading.Lock()


class CrimsonParkerDetector:
    """
    Every conductivity and temperature sensor judged against what its own past
    and the other core sites predict for it. One Finding per site, sensor and
    rule that crossed its calibrated threshold.
    """

    name = "crimson_parker"
    RULES = cpm.RULES
    # A missing site drops out of the Gaussian, so leaving one out is the same as it going quiet
    SITE_CHOICE = (DONT_FLAG, LEAVE_OUT)
    # network_range has the two-readings rule in its score, and anomaly_state is a run by nature
    min_steps = 1
    FILES = (CALIBRATION,)
    # Storms are in the model. A rain gate on top would allow for them twice
    BUILTIN_SUPPORT = ("rain",)
    wants_weather = False

    def __init__(self, calibration):
        self.calibration = calibration
        self.params = {**cpm.PARAMS, **calibration.get("params", {})}
        self.net = {
            key: (np.asarray(value) if isinstance(value, list) and key != "sites" else value)
            for key, value in calibration["network"].items()
        }
        self.sites = list(self.net["sites"])
        self.core = np.array([site in calibration["core"] for site in self.sites])
        self.rates = {rule: cpm.Q_TOTAL for rule in self.RULES}
        self.typed = {}
        self.theta = {}
        for variable, entry in calibration["variables"].items():
            self.theta[variable] = cpm.draws_of(
                entry["posterior"], len(entry["sites"]), int(entry["n_features"]), self.net
            )

    @classmethod
    def load(cls, checkpoint_dir, device="cpu", **kw):  # noqa: ARG003 (the contract passes it)
        """Reads the calibration. device is only here for the contract."""
        path = Path(checkpoint_dir) / CALIBRATION
        if not path.exists():
            raise CheckpointError(
                f"no {CALIBRATION} in {checkpoint_dir}. Make one with "
                f"scripts/calibrate_crimson_parker.py."
            )
        calibration = json.loads(path.read_text())
        if calibration.get("model") != "crimson_parker" or not calibration.get("variables"):
            raise DetectorError(f"{path} isn't a Crimson Parker calibration")
        version = calibration.get("format_version", 1)
        if not isinstance(version, int) or version > FORMAT_VERSION:
            raise CheckpointError(
                f"{path} is format {version}, and this StrawberryWatch reads up to "
                f"{FORMAT_VERSION}. It needs a newer StrawberryWatch installed first."
            )
        return cls(calibration, **kw)

    @classmethod
    def cached(cls, checkpoint_dir, device="cpu", **kw):  # noqa: ARG003 (the contract passes it)
        key = (str(checkpoint_dir), cls.name)
        with _cache_lock:
            if key not in _cache:
                _cache[key] = cls.load(checkpoint_dir, device, **kw)
            return _cache[key]

    @property
    def table_names(self):
        """In-service sites the calibration covers, most clean days first."""
        from strawberrywatch import inventory as inventory_module

        inventory = inventory_module.load()
        out = []
        for site in self.sites:
            if site not in inventory.sites:
                continue
            scored = inventory.site(site).scored_variables
            if any(v in scored for v in self.calibration["variables"]):
                out.append(site)
        days = self.calibration.get("clean_days", {})
        return sorted(out, key=lambda s: (-float(days.get(s, 0.0)), s))

    def set_rain_gate(self, rain_gate=None):
        """Storms are in the model already. Rain settings are taken and not used."""

    def set_sensitivity(self, rates=None, thresholds=None):
        """
        Sets the false alarm rate per test, plus any hand-typed thresholds.
        rates is {rule: whole-model rate} and thresholds is
        {"site.variable.rule": value}. New thresholds come from the calibrated tails.
        """
        self.rates = {rule: float((rates or {}).get(rule, cpm.Q_TOTAL)) for rule in self.RULES}
        self.typed = {key: float(v) for key, v in (thresholds or {}).items()}

    def base_threshold(self, key, rule):
        """One sensor's threshold for one test."""
        typed = self.typed.get(f"{key}.{rule}")
        if typed is not None:
            return typed
        site, variable = key.split(".", 1)
        tail = self.calibration["variables"][variable]["tests"][site][rule]
        rate = self.rates.get(rule, cpm.Q_TOTAL)
        if abs(rate - self.calibration.get("q_total", cpm.Q_TOTAL)) < 1e-15:
            return float(tail["threshold"])
        return wsm.threshold_for(tail, cpm.per_test(rate))

    def scores(self, tables, weather=None, leave_out=None):  # noqa: ARG002 (storms come from depth)
        """Every judged step of every sensor, both tests."""
        leave_out = check_leave_out(self, leave_out)
        return self._score(tables, leave_out)[0]

    def findings(self, tables, weather=None, leave_out=None):  # noqa: ARG002 (storms come from depth)
        """What fired, built from scores() so the two always agree."""
        leave_out = check_leave_out(self, leave_out)
        rows, readings = self._score(tables, leave_out)
        found = []
        for hit in notice(rows, self.min_steps, 1.0):
            found.append(
                Finding(
                    site=hit.site,
                    variable=hit.variable,
                    rule=hit.rule,
                    peak=hit.peak,
                    threshold=hit.threshold,
                    when=hit.when,
                    readings=readings.get((hit.site, hit.variable), pd.Series(dtype=float)),
                )
            )
        return found

    def frames(self, tables, leave_out=()):
        """
        The tables on one 15 minute grid as {variable: frame of sites}, depth
        included. A left out, missing or switched off sensor is all NaN, which
        the model reads as not reporting.
        """
        from strawberrywatch import inventory as inventory_module
        from strawberrywatch.ingest.raw_data_loader import tidy_channels

        inventory = inventory_module.load()
        tidy = {}
        for site in self.sites:
            raw = tables.get(site)
            if site in leave_out or raw is None or raw.empty or site not in inventory.sites:
                continue
            tidy[site] = tidy_channels(utc_indexed(site, raw))
        if not tidy:
            return None
        lo = min(f.index.min() for f in tidy.values()).floor("15min")
        hi = max(f.index.max() for f in tidy.values()).floor("15min")
        grid = pd.date_range(lo, hi, freq="15min", tz="UTC")
        out = {}
        for variable in ("depth", *self.calibration["variables"]):
            columns = {}
            for site in self.sites:
                frame = tidy.get(site)
                scored = (
                    site in inventory.sites and variable in inventory.site(site).scored_variables
                )
                if frame is None or variable not in frame.columns or not scored:
                    columns[site] = pd.Series(np.nan, index=grid)
                    continue
                columns[site] = wsm.on_grid(frame[variable]).reindex(grid)
            out[variable] = pd.DataFrame(columns, index=grid)
        return out

    def _score(self, tables, leave_out):
        """Returns (scores, {(site, variable): readings})."""
        frames = self.frames(tables, leave_out)
        if frames is None:
            return [], {}
        grid = frames["depth"].index
        core_sites = [s for s, c in zip(self.sites, self.core, strict=True) if c]
        signal = cpm.storm_signal(frames["depth"], core_sites, self.params)
        storm = cpm.storm_state(signal.to_numpy(), self.calibration["storm_hmm"])
        # Before a full baseflow window the storm signal can't be known, so those steps aren't judged
        judged = grid >= grid[0] + pd.Timedelta(hours=float(self.params["baseflow_hours"]))
        x = cpm.design(grid, signal.to_numpy(), storm, len(self.sites), self.params)

        rows, readings = [], {}
        for variable, entry in self.calibration["variables"].items():
            values = frames[variable]
            y = cpm.transform(variable, values.to_numpy(dtype=float))
            y = (y - _numbers(entry["centre"])) / _numbers(entry["scale"])
            hmms = [entry["residual_hmm"].get(s) for s in self.sites]
            stats, _ = cpm.score(y, x, storm, self.theta[variable], self.core, hmms, self.params)
            for j, site in enumerate(self.sites):
                tests = entry["tests"].get(site)
                if tests is None or site in leave_out:
                    continue
                key = f"{site}.{variable}"
                for rule in self.RULES:
                    if rule not in tests:
                        continue
                    base = self.base_threshold(key, rule)
                    statistic = stats[rule][:, j]
                    for i in np.flatnonzero(judged & np.isfinite(statistic)):
                        rows.append(
                            Score(site, variable, rule, grid[i], float(statistic[i]), base, base)
                        )
                readings[(site, variable)] = values[site].dropna()
        return rows, readings


def _numbers(values):
    """A JSON list as floats, with null read as NaN (a site the calibration had no data for)."""
    return np.array([np.nan if v is None else float(v) for v in values])


__all__ = ["CALIBRATION", "CrimsonParkerDetector"]
