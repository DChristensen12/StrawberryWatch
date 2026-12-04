"""
Reading a trained checkpoint without needing this repository around it.

Training writes {name}_weights.pt and {name}_metadata.pkl into the model's own
folder, paths.model_dir(name). That only works in a checkout, and the functions
here take the directory as an argument.

The metadata pickle holds a live sklearn StandardScaler. Unpickling it needs
sklearn, and the same version that wrote it. Normalizing is just a mean and a
scale. We pull those two arrays out once and store them as JSON, and serving
doesn't need sklearn.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

SIDECAR_SUFFIX = "_serving.json"
# The newest sidecar layout this code reads. A sidecar without one is 1, and 2
# adds daily_refit and level_line_in_rain
FORMAT_VERSION = 2

# Everything detect_anomalies looks up per site. Kept in one place because the
# sidecar and the pickle both have to carry all of it or neither is usable.
_CALIBRATION_KEYS = ("error_median", "error_iqr", "node_thresholds", "cond_median", "cond_iqr")


class CheckpointError(RuntimeError):
    """Something about the checkpoint on disk stops us building a model from it."""


class Checkpoint:
    """
    One trained model's weights path plus everything needed to run it.

    Not the model itself. Building the model needs torch, and some useful
    things to do with a checkpoint (check which sites it covers, check which
    features it wants) shouldn't cost a torch import.
    """

    def __init__(
        self,
        weights_path,
        feature_cols,
        location_to_idx,
        means,
        scales,
        calibration,
        architecture=None,
        source=None,
        rain_model=None,
        daily_refit=None,
        level_line_in_rain=False,
    ):
        self.weights_path = Path(weights_path)
        self.feature_cols = list(feature_cols)
        self.location_to_idx = dict(location_to_idx)
        self.means = list(means)
        self.scales = list(scales)
        self.calibration = calibration
        self.architecture = architecture or {}
        self.source = source
        # The Open-Meteo model its rain_mm came from in training. None is the default one
        self.rain_model = rain_model
        # {"days", "min_readings"} when Rule 2's usual level is refitted each midnight
        self.daily_refit = daily_refit
        # Whether rain raises Rule 2's line the way it raises Rule 1's
        self.level_line_in_rain = bool(level_line_in_rain)

    @property
    def sites(self):
        """Site names in node-index order, which is the order the model expects."""
        return [s for s, _ in sorted(self.location_to_idx.items(), key=lambda kv: kv[1])]

    def normalization(self):
        """{feature: (mean, scale)}, looked up by name, not position."""
        return dict(zip(self.feature_cols, zip(self.means, self.scales, strict=True), strict=True))

    def detection_metadata(self):
        """The dict detect_anomalies reads. Same keys the training path pickles."""
        return {
            "feature_cols": self.feature_cols,
            "location_to_idx": self.location_to_idx,
            **self.calibration,
            "level_line_in_rain": self.level_line_in_rain,
        }

    def as_dict(self):
        architecture = dict(self.architecture)
        # Inside architecture, which code from before rain_model passes to the
        # model class. That fails, so an older install refuses the checkpoint
        # instead of feeding it the default rain. Left out when unset, so
        # sidecars from before it are unchanged
        if self.rain_model:
            architecture["rain_model"] = self.rain_model
        return {
            "format_version": FORMAT_VERSION,
            "feature_cols": self.feature_cols,
            "location_to_idx": self.location_to_idx,
            "means": self.means,
            "scales": self.scales,
            "architecture": architecture,
            **self.calibration,
            **({"daily_refit": self.daily_refit} if self.daily_refit else {}),
            **({"level_line_in_rain": True} if self.level_line_in_rain else {}),
        }


def _paths(checkpoint_dir, model_name):
    d = Path(checkpoint_dir).expanduser()
    return (
        d / f"{model_name}_weights.pt",
        d / f"{model_name}_metadata.pkl",
        d / f"{model_name}{SIDECAR_SUFFIX}",
    )


def _from_blob(blob, weights, source, scaler=None):
    version = blob.get("format_version", 1)
    if not isinstance(version, int) or version > FORMAT_VERSION:
        raise CheckpointError(
            f"{source} is format {version}, and this StrawberryWatch reads up to "
            f"{FORMAT_VERSION}. It needs a newer StrawberryWatch installed first."
        )
    feature_cols = blob.get("feature_cols")
    location_to_idx = blob.get("location_to_idx")
    if not feature_cols or not location_to_idx:
        raise CheckpointError(
            f"{source} has no feature_cols or no location_to_idx, so there is no way "
            f"to know what columns the model wants or what order its nodes are in. "
            f"Retrain, or point at a different checkpoint."
        )

    if scaler is not None:
        means, scales = list(scaler.mean_), list(scaler.scale_)
    else:
        means, scales = blob.get("means"), blob.get("scales")
    if means is None or scales is None:
        raise CheckpointError(f"{source} carries no normalization stats")
    if not (len(means) == len(scales) == len(feature_cols)):
        raise CheckpointError(
            f"{source} has {len(feature_cols)} features but {len(means)} means and "
            f"{len(scales)} scales. These line up by position, so a mismatch means "
            f"the file was written by something that disagreed about the feature set."
        )

    calibration = {k: blob.get(k, {}) for k in _CALIBRATION_KEYS}
    if not calibration["node_thresholds"]:
        raise CheckpointError(
            f"{source} has no node_thresholds. Detection compares each site against "
            f"its own calibrated bar and will not invent one, so every node would be "
            f"skipped and the run would look clean no matter what the water did."
        )

    # The sidecar keeps rain_model in architecture (see as_dict), the pickle beside it
    architecture = dict(blob.get("architecture") or {})
    rain_model = architecture.pop("rain_model", None) or blob.get("rain_model")
    return Checkpoint(
        weights_path=weights,
        feature_cols=feature_cols,
        location_to_idx=location_to_idx,
        means=means,
        scales=scales,
        calibration=calibration,
        architecture=architecture,
        source=source,
        rain_model=rain_model,
        daily_refit=blob.get("daily_refit"),
        level_line_in_rain=blob.get("level_line_in_rain", False),
    )


def load_checkpoint(checkpoint_dir, model_name="dusk_crayfish"):
    """
    Read a checkpoint out of one directory.

    Prefers the JSON sidecar if it's there, because that path skips the pickle
    and sklearn. Falls back to the metadata pickle, which every checkpoint
    trained so far has.
    """
    weights, meta_pickle, sidecar = _paths(checkpoint_dir, model_name)
    if not weights.exists():
        raise CheckpointError(
            f"no weights at {weights}. The checkpoint directory is passed in rather "
            f"than discovered, so this is usually a wrong path, not a missing model."
        )

    if sidecar.exists():
        return _from_blob(json.loads(sidecar.read_text()), weights, str(sidecar))

    if not meta_pickle.exists():
        raise CheckpointError(
            f"found weights at {weights} but neither {sidecar.name} nor "
            f"{meta_pickle.name} beside them. Weights alone do not say what features "
            f"the model wants, what order its nodes are in, or where its thresholds sit."
        )

    # Unpickling runs whatever the file references. It's only safe on a
    # checkpoint you produced, and that's the other reason for the sidecar. The
    # dashboard hash-checks the sidecar before loading and never gets here.
    with open(meta_pickle, "rb") as f:
        blob = pickle.load(f)  # nosec B301
    return _from_blob(blob, weights, str(meta_pickle), scaler=blob.get("scaler"))


def export_sidecar(checkpoint_dir, model_name="dusk_crayfish"):
    """
    Write the JSON sidecar next to an existing pickle, and return its path.

    Run this once per checkpoint before shipping it anywhere that should not be
    unpickling our files or matching our sklearn version.
    """
    ckpt = load_checkpoint(checkpoint_dir, model_name)
    _, _, sidecar = _paths(checkpoint_dir, model_name)
    sidecar.write_text(json.dumps(ckpt.as_dict(), indent=2, sort_keys=True))
    return sidecar
