"""
The one object an outside caller needs to run Dusk Crayfish.

Hand it a directory with a checkpoint in it and Night Heron's site tables, get
back a Finding for whatever fired. This module doesn't read settings.yaml,
resolve a repository root, open a .env, or import the ingest package. Every
setting is a constructor argument with our value as the default.

Loading is cached by directory and device. The caller is a daemon that loops
every twenty seconds, and reading weights off disk every pass would be silly.
"""

from __future__ import annotations

import logging
import threading

import numpy as np
import pandas as pd

from strawberrywatch.serving import windows
from strawberrywatch.serving.checkpoint import CheckpointError, load_checkpoint
from strawberrywatch.serving.contract import (
    DONT_FLAG,
    DetectorError,
    Finding,
    Score,
    check_leave_out,
    utc_indexed,
)

logger = logging.getLogger(__name__)

DEFAULT_WINDOW = 24

# Raw logger column names to what the model calls them. Copied from
# ingest/data_loader.py to keep ingest out of our imports.
COLUMNS = {
    "Meter_Hydros21_Cond": "conductivity",
    "Meter_Hydros21_Depth": "depth",
    "Meter_Hydros21_Temp": "temperature",
}

WEATHER = ("rain_mm", "air_temp_c", "shortwave_radiation")

# Open-Meteo models a checkpoint's rain can come from, and the weather column
# each arrives in. Copied from ingest/historical_weather_client.py for the same reason.
RAIN_MODELS = {"ncep_nbm_conus": "rain_nbm_mm"}

# One entry per (directory, model, device). It stays small and lives long, and
# a plain dict under a lock is enough.
_cache = {}
_cache_lock = threading.Lock()


class DuskCrayfishDetector:
    """
    Dusk Crayfish, loaded and ready to score.

    No base class shared with Cobble Shoal's detector in cobble.py. Their insides
    have little in common. The two only agree on contract.py: raw site tables
    in, Findings out.
    """

    name = "dusk_crayfish"
    # As detect_anomalies names them in rules_fired
    RULES = ("forecast_residual", "level_shift")
    # Only "don't flag". A site whose newest input is filled in instead of
    # measured makes false alarms downstream (footbridge did this to oxford
    # twice). Leaving a site out needs a retrain with it dropped first.
    SITE_CHOICE = (DONT_FLAG,)
    # All a checkpoint folder needs for load() to work with no checkout around it
    FILES = ("dusk_crayfish_weights.pt", "dusk_crayfish_serving.json")

    def __init__(
        self,
        model,
        checkpoint,
        device,
        window=DEFAULT_WINDOW,
        operating_point=None,
        rain_params=None,
        imputation_limit_hours=3.0,
        grid="15min",
    ):
        self.model = model
        self.checkpoint = checkpoint
        self.device = device
        self.window = window
        self.operating_point = operating_point
        self.rain_params = rain_params
        self.imputation_limit_hours = imputation_limit_hours
        self.grid = grid
        self.level_baseline = None
        self._normalization = checkpoint.normalization()
        if checkpoint.rain_model and checkpoint.rain_model not in RAIN_MODELS:
            raise CheckpointError(
                f"{checkpoint.source} trained on {checkpoint.rain_model} rain, which no "
                f"weather column carries. Known: {', '.join(RAIN_MODELS)}"
            )

    @classmethod
    def load(
        cls,
        checkpoint_dir,
        model_name="dusk_crayfish",
        device="cpu",
        window=DEFAULT_WINDOW,
        operating_point=None,
        rain_params=None,
        imputation_limit_hours=3.0,
        grid="15min",
    ):
        """
        Build the model and load its weights.

        torch and torch_geometric are imported here to keep importing this
        package cheap. The Django daemon imports us at startup and only pays for
        torch on the first cycle that scores something.
        """
        import torch

        from strawberrywatch.models.Dusk_Crayfish import DuskCrayfish

        checkpoint = load_checkpoint(checkpoint_dir, model_name)
        model = DuskCrayfish(
            num_node_features=len(checkpoint.feature_cols),
            num_nodes=len(checkpoint.location_to_idx),
            **checkpoint.architecture,
        )
        state = torch.load(checkpoint.weights_path, map_location=device, weights_only=True)
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            raise DetectorError(
                f"weights at {checkpoint.weights_path} do not fit the model described by "
                f"{checkpoint.source}. Usually the checkpoint predates recording its own "
                f"architecture and the fallback guess was wrong. Underlying error: {exc}"
            ) from exc
        model.to(device).eval()

        return cls(
            model,
            checkpoint,
            device,
            window,
            operating_point,
            rain_params,
            imputation_limit_hours,
            grid,
        )

    @classmethod
    def cached(cls, checkpoint_dir, model_name="dusk_crayfish", device="cpu", **kw):
        """Same as load, but a repeat call for the same checkpoint reuses the model."""
        key = (str(checkpoint_dir), model_name, str(device))
        with _cache_lock:
            if key not in _cache:
                _cache[key] = cls.load(checkpoint_dir, model_name, device, **kw)
            return _cache[key]

    @property
    def sites(self):
        return self.checkpoint.sites

    @property
    def features(self):
        return list(self.checkpoint.feature_cols)

    @property
    def table_names(self):
        """Night Heron tables this reads. Its site names already are their table names."""
        return self.sites

    @property
    def wants_weather(self):
        return any(c in self.features for c in WEATHER)

    @property
    def min_steps(self):
        """How many steps over its line either rule needs before it fires."""
        from strawberrywatch.anomalies.anomaly_detector import MIN_TIMESTEPS_OVER_THRESHOLD

        return (self.operating_point or {}).get("min_timesteps_over", MIN_TIMESTEPS_OVER_THRESHOLD)

    def bar(self, rule, site):
        """
        The calibrated line for one rule at one site, before rain moves it. Rule 1
        is held to the node's threshold and Rule 2 to the flat k, the same split
        main.py reports.
        """
        from strawberrywatch.anomalies.anomaly_detector import LEVEL_SHIFT_K

        if rule == "forecast_residual":
            return float(self.checkpoint.calibration.get("node_thresholds", {}).get(site, np.nan))
        return float((self.operating_point or {}).get("level_shift_k", LEVEL_SHIFT_K))

    @property
    def refits_daily(self):
        return bool(self.checkpoint.daily_refit)

    @property
    def refit_days(self):
        return int((self.checkpoint.daily_refit or {}).get("days", 14))

    def refit_daily(self, tables, end):
        """
        Rule 2's usual level for each site, {site: [median, iqr]} in uS/cm, from the
        conductivity of the checkpoint's daily_refit days before end. A site needs
        its min_readings.
        """
        settings = self.checkpoint.daily_refit
        out = {}
        for site in self.sites:
            frame = tables.get(site)
            if frame is None or "Meter_Hydros21_Cond" not in frame:
                continue
            values = pd.to_numeric(frame["Meter_Hydros21_Cond"], errors="coerce")
            values = values[values.index >= end - pd.Timedelta(days=settings["days"])].dropna()
            if len(values) < settings["min_readings"]:
                continue
            q25, median, q75 = np.percentile(values.to_numpy(dtype=float), [25, 50, 75])
            out[site] = [float(median), float(q75 - q25)]
        return out

    def use_daily(self, fitted):
        """
        Judge Rule 2 against refit_daily's levels. A site left out keeps its
        calibrated level, and no spread goes under the calibrated one. None puts
        every site back.
        """
        self.level_baseline = fitted or None

    def _metadata(self):
        metadata = self.checkpoint.detection_metadata()
        if not self.level_baseline:
            return metadata
        mean, scale = self._normalization["conductivity"]
        median, iqr = dict(metadata["cond_median"]), dict(metadata["cond_iqr"])
        for site, (level, spread) in self.level_baseline.items():
            if site in median and site in iqr:
                median[site] = (level - mean) / scale
                iqr[site] = max(spread / scale, iqr[site])
        return {**metadata, "cond_median": median, "cond_iqr": iqr}

    def _judge(self, tables, weather):
        """Stack the tables, merge weather and run score(). (frame, result), or None if there's nothing to judge."""
        frame = self._frame(tables)
        if frame.empty:
            logger.info("%s: none of %s had readings", self.name, ", ".join(self.sites))
            return None
        if "conductivity" not in frame.columns:
            # Both rules score it, and _fill_absent would otherwise hand
            # detect_anomalies the training mean in place of a reading
            logger.info("%s: no conductivity column on any table, nothing to judge", self.name)
            return None

        weather = _own_rain(weather, self.checkpoint.rain_model)
        frame, got_weather = _merge_weather(frame, self.features, weather)
        if not got_weather:
            logger.info("%s: scoring without weather context", self.name)
        # not the training mean _fill_absent gives a missing column, which reads as steady rain
        got_rain = got_weather and "rain_mm" in frame.columns

        sensor_cols = [c for c in self.features if c in frame.columns] + ["location"]
        frame = _fill_absent(frame[sensor_cols], self.features, self._normalization)

        rain = frame["rain_mm"] if got_rain else None
        result = self.score(frame, rain=rain)
        if not result["windows"]:
            logger.info("%s: not enough consecutive readings to fill a window", self.name)
            return None
        return frame, result

    def scores(self, tables, weather=None, leave_out=None):
        """
        Every step either rule judged, with the line it had to cross.

        The same run findings() makes, handed out step by step: only judged
        sites, only the timesteps a sensor really reported at, which are the
        ones the rules count. notice() over these at a scale of 1 gives back
        what findings() fires.
        """
        check_leave_out(self, leave_out)
        judged = self._judge(tables, weather)
        if judged is None:
            return []
        _, result = judged
        stamps = pd.DatetimeIndex(result["timestamps"])
        out = []
        for site, verdict in result["verdicts"].items():
            if not verdict.get("judged"):
                continue
            times = stamps[verdict["real_timesteps"]]
            for rule, key in (("forecast_residual", "rule1"), ("level_shift", "rule2")):
                detail = verdict[key]
                base = self.bar(rule, site)
                for when, value, line in zip(
                    times, detail["score"], detail["threshold"], strict=True
                ):
                    if np.isfinite(line):
                        out.append(
                            Score(site, "conductivity", rule, when, float(value), float(line), base)
                        )
        return out

    def findings(self, tables, weather=None, leave_out=None):
        """
        Score Night Heron's site tables and say what fired.

        tables is {table: DataFrame} indexed by reading time, raw logger columns.
        weather is Open-Meteo on its 15 minute UTC index, or None. Comes back as a
        list of Finding, empty when no site fired or none could be judged.
        """
        check_leave_out(self, leave_out)
        judged = self._judge(tables, weather)
        if judged is None:
            return []
        frame, result = judged

        stamps = result["timestamps"]

        found = []
        for site, verdict in result["verdicts"].items():
            if not verdict.get("judged") or not verdict.get("flagged"):
                continue
            readings = frame.loc[frame["location"] == site, "conductivity"].dropna()
            for rule in verdict["rules_fired"]:
                detail = verdict["rule1" if rule == "forecast_residual" else "rule2"]
                crossed = detail.get("over_timesteps")
                when = (
                    stamps[int(np.argmax(crossed))]
                    if crossed is not None and crossed.any()
                    else result["window_end"]
                )
                found.append(
                    Finding(
                        site=site,
                        variable="conductivity",
                        rule=rule,
                        peak=float(detail["peak_deviation"]),
                        # The calibrated bar, not wherever rain had it at the peak
                        threshold=self.bar(rule, site),
                        when=when,
                        readings=readings,
                    )
                )
        return found

    def _frame(self, tables):
        """
        The site tables stacked into the one long frame score() reads.

        Only the logger columns this model knows come along. Weather or other
        extras on a table can't collide with what _merge_weather adds. A site
        with no table or no rows is skipped, since one dead logger shouldn't stop
        the other three being scored.
        """
        frames = []
        for site in self.sites:
            raw = tables.get(site)
            if raw is None or raw.empty:
                continue
            raw = utc_indexed(site, raw)
            raw = raw[[c for c in COLUMNS if c in raw.columns]].rename(columns=COLUMNS)
            frames.append(raw.assign(location=site))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames).rename_axis("datetime").sort_index()

    def expected_cadence(self, frame):
        """
        What one window covers, given how often this frame samples.

        The window is 24 rows, not 24 hours. On our 15 minute grid that is six
        hours of creek. Hand the same model 5 minute data and the same 24 rows is
        two hours, and the dynamics it learned no longer line up. The model
        doesn't check this. A caller that cares should.
        """
        step = windows.cadence(frame)
        return None if step is None else step * self.window

    def score(self, frame, rain=None):
        """
        Run the model over a frame of readings and judge every site.

        frame is one row per (timestamp, location), DatetimeIndex in UTC, one
        column per feature in self.features. Clock features get added for you if
        they are absent.

        rain is an optional Series of rain_mm indexed by time. Without it the rain
        adjustment doesn't engage, and Rule 1 compares against its dry weather
        bar during a storm. That errs toward more alerts, and we note it in the
        result.

        Returns {"verdicts": {...}, "windows": int, "window_end": Timestamp or None,
        "timestamps": [...], "rain_applied": bool}. verdicts is what
        detect_anomalies returns, keyed by site, and is empty when there was not
        enough data to build a window. timestamps are the window ends the rules'
        over_timesteps line up with.
        """
        from strawberrywatch.anomalies.anomaly_detector import detect_anomalies
        from strawberrywatch.utils.graph_utils import create_graph_topology

        frame = windows.add_time_features(frame)
        sequences, targets, stamps, node_mask = windows.build_windows(
            frame,
            self.checkpoint.feature_cols,
            self.checkpoint.location_to_idx,
            self._normalization,
            self.window,
            self.imputation_limit_hours,
            self.grid,
        )

        if len(sequences) == 0:
            return {
                "verdicts": {},
                "windows": 0,
                "window_end": None,
                "timestamps": [],
                "rain_applied": False,
            }

        edge_index, _, _ = create_graph_topology(
            location_to_idx=self.checkpoint.location_to_idx,
            device=self.device,
            announce=False,
        )

        # detect_anomalies reads two things off the raw frame: which steps a site
        # really reported at, and rain. It wants both on one frame. We attach rain
        # here and leave its signature alone.
        raw = frame
        if rain is not None:
            raw = frame.copy()
            raw["rain_mm"] = pd.Series(rain).reindex(frame.index)

        verdicts, _ = detect_anomalies(
            self.model,
            sequences,
            targets,
            stamps,
            node_mask,
            edge_index,
            self._metadata(),
            df_original=raw,
            locations=self.sites,
            device=self.device,
            operating_point=self.operating_point,
            rain_params=self.rain_params,
        )

        return {
            "verdicts": verdicts,
            "windows": len(sequences),
            "window_end": stamps[-1],
            "timestamps": stamps,
            "rain_applied": rain is not None,
        }


def _own_rain(weather, rain_model):
    """weather with rain_mm taken from the column of the model the checkpoint's rain came from."""
    if not rain_model or weather is None:
        return weather
    column = RAIN_MODELS[rain_model]
    # no column means no rain, never the default model's in its place
    out = weather.drop(columns=["rain_mm"], errors="ignore")
    return out.rename(columns={column: "rain_mm"}) if column in out.columns else out


def _merge_weather(frame, features, weather):
    """
    Merge the weather columns the model trained on, if the caller had any.

    Night Heron doesn't store weather, and whoever calls us fetches it. A missing
    column stays absent and _fill_absent gives it the training mean. The model
    loses its weather context, mostly felt during storms, but still runs.
    Returns whether any weather made it in.
    """
    wanted = [c for c in WEATHER if c in features]
    if not wanted or weather is None or weather.empty:
        return frame, False

    have = [c for c in wanted if c in weather.columns]
    if not have:
        return frame, False

    # Weather is on its own 15 minute grid. Snap each reading to the quarter hour
    # it falls in, since exact timestamps won't match.
    keyed = frame.copy()
    keyed["_quarter"] = keyed.index.floor("15min")
    merged = keyed.merge(
        weather[have].resample("15min").mean(),
        how="left",
        left_on="_quarter",
        right_index=True,
    ).drop(columns=["_quarter"])
    merged.index = frame.index
    return merged, True


def _fill_absent(frame, features, normalization):
    """
    Give every trained feature a column, filling any we could not get.

    A missing feature gets its training mean, which lands on zero once the window
    builder normalizes. main.py does the same when a weather fetch fails mid run.
    It means "no signal", not "a reading of zero".
    """
    out = frame.copy()
    for name in features:
        if name not in out.columns:
            out[name] = normalization[name][0]
    return out


__all__ = ["DuskCrayfishDetector", "DetectorError", "CheckpointError"]
