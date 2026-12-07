"""Crimson Parker's math, and its detector held to the serving contract before it's registered."""

import math
import shutil

import numpy as np
import pandas as pd
import pytest

from strawberrywatch import inventory as inventory_module
from strawberrywatch import paths
from strawberrywatch.models import Crimson_Parker as cpm


def _net():
    inventory = inventory_module.load()
    isolated = set(inventory.isolated())
    sites = [s for s in inventory.scored_sites() if s not in isolated]
    core = np.array([inventory.site(s).source != "balance_hydrologics" for s in sites])
    return cpm.network(inventory, sites), sites, core


def _theta(net, n_features, draws=3, seed=0):
    """A few made-up posterior draws, enough to exercise the scoring."""
    rng = np.random.default_rng(seed)
    n = len(net["sites"])
    u = rng.normal(0.0, 0.3, (draws, cpm.n_params(n, n_features)))
    u[:, n * n_features : n * n_features + n] += 2.0
    return cpm.draws_of(u, n, n_features, net)


def _data(n_sites, steps=300, n_features=5, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1.0, (steps, n_sites)).cumsum(axis=0) * 0.1
    x = rng.normal(0.0, 1.0, (steps, n_sites, n_features))
    x[:, :, 0] = 1.0
    storm = (rng.random(steps) < 0.2).astype(float)
    y[rng.random(y.shape) < 0.1] = np.nan
    return y, x, storm


def test_the_covariance_is_a_covariance():
    net, sites, _ = _net()
    cov = cpm.covariance(0.8, 3.0, 0.3, net)
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    # The forks only meet at oxford, so a south fork site is closer to the next one
    # down its own fork than to anything on the north fork
    south, below = sites.index("south_fork_1"), sites.index("south_fork_2")
    north = sites.index("north_fork_0")
    assert cov[south, below] > cov[south, north] > 0.0
    assert "codornices" not in sites


def test_the_grouped_likelihood_matches_one_step_at_a_time():
    net, sites, _ = _net()
    n = len(sites)
    y, x, storm = _data(n, steps=200)
    keep = np.ones_like(y, dtype=bool)
    stats = cpm.sufficient(y, x, storm, keep)
    psi = np.random.default_rng(2).normal(0.0, 0.5, n + 4)
    prior = cpm.flat_beta_prior(n, x.shape[2])
    ll, centre, _ = cpm.collapsed_likelihood(psi, stats, net, x.shape[2], prior)

    phi = np.tanh(psi[:n])
    rest = 1.0 / (1.0 + np.exp(-psi[n:]))
    cov = cpm.covariance(
        cpm.SILL_MAX * rest[0], net["max_range"] * rest[1], cpm.SILL_MAX * rest[2], net
    )
    storm_sd = 1.0 + (cpm.STORM_MAX - 1.0) * rest[3]
    p, k = x.shape[2], n * x.shape[2]
    gram, linear, quad, const = np.zeros((k, k)), np.zeros(k), 0.0, 0.0
    for t in range(1, y.shape[0]):
        ok = np.isfinite(y[t]) & np.isfinite(y[t - 1])
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        c = 1.0 + (storm_sd**2 - 1.0) * storm[t]
        w = np.zeros((n, n))
        w[np.ix_(idx, idx)] = np.linalg.inv(cov[np.ix_(idx, idx)]) / c
        resid = np.where(ok, y[t] - phi * np.nan_to_num(y[t - 1]), 0.0)
        design = np.zeros((n, k))
        for s in idx:
            design[s, s * p : (s + 1) * p] = x[t, s] - phi[s] * x[t - 1, s]
        gram += design.T @ w @ design
        linear += design.T @ w @ resid
        quad += resid @ w @ resid
        const -= 0.5 * idx.size * math.log(2 * math.pi * c)
        const -= 0.5 * np.linalg.slogdet(cov[np.ix_(idx, idx)])[1]
    total = gram + prior[1]
    solved = np.linalg.solve(total, linear)
    brute = const - 0.5 * quad + 0.5 * linear @ solved
    brute += 0.5 * np.linalg.slogdet(prior[1])[1] - 0.5 * np.linalg.slogdet(total)[1]
    assert ll == pytest.approx(brute, rel=1e-9)
    assert np.allclose(centre, solved)


def test_one_sites_depth_cant_call_a_storm():
    """A hydrant break moves one site's depth, not the creek-wide rise the model reads."""
    _, sites, core = _net()
    core_sites = [s for s, c in zip(sites, core, strict=True) if c]
    index = pd.date_range("2026-03-18", periods=96 * 3, freq="15min", tz="UTC")
    depth = pd.DataFrame(200.0, index=index, columns=sites)
    before = cpm.storm_signal(depth, core_sites)
    depth.loc[index[-8:], "north_fork_0"] *= 1.15
    after = cpm.storm_signal(depth, core_sites)
    assert np.allclose(before, after, equal_nan=True)
    x = cpm.design(index, after.to_numpy(), np.zeros(len(index)), len(sites))
    assert np.allclose(x[:, 0], x[:, sites.index("north_fork_0")], equal_nan=True)


def test_the_filters_never_look_ahead():
    hmm = {
        "start": [0.9, 0.1],
        "transition": [[0.95, 0.05], [0.2, 0.8]],
        "mean": [0.0, 0.5],
        "var": [1.0, 9.0],
        "watched": 1,
    }
    series = np.random.default_rng(3).normal(0.0, 1.0, 200)
    changed = series.copy()
    changed[150:] += 40.0
    a, b = cpm.filter_log_odds(series, hmm), cpm.filter_log_odds(changed, hmm)
    assert np.array_equal(a[:150], b[:150])
    assert not np.array_equal(a[150:], b[150:])


def test_missing_readings_are_never_scored():
    net, sites, core = _net()
    y, x, storm = _data(len(sites))
    theta = _theta(net, x.shape[2])
    z, signed = cpm.network_z(y, x, storm, theta, core, horizon=4)
    assert np.isnan(z[np.isnan(y)]).all()
    assert np.isnan(signed[np.isnan(y)]).all()


def test_core_sites_never_lean_on_legacy_sites():
    net, sites, core = _net()
    y, x, storm = _data(len(sites))
    theta = _theta(net, x.shape[2])
    z, _ = cpm.network_z(y, x, storm, theta, core, horizon=4)
    moved = y.copy()
    moved[:, ~core] += 25.0
    z2, _ = cpm.network_z(moved, x, storm, theta, core, horizon=4)
    assert np.array_equal(np.isnan(z[:, core]), np.isnan(z2[:, core]))
    assert np.allclose(z[:, core], z2[:, core], equal_nan=True)


def test_chunks_score_the_same_as_one_pass():
    net, sites, core = _net()
    y, x, storm = _data(len(sites), steps=500)
    theta = _theta(net, x.shape[2])
    whole, _ = cpm.network_z(y, x, storm, theta, core, horizon=4, chunk=10_000)
    pieces, _ = cpm.network_z(y, x, storm, theta, core, horizon=4, chunk=97)
    assert np.allclose(whole, pieces, equal_nan=True)


# The serving contract, the same checks tests/test_serving_conformance.py makes of a
# registered model. Crimson Parker isn't registered yet, so it's handed in by hand

CONTRACT = (
    "test_every_alert_type_fits_their_column",
    "test_an_obvious_step_comes_back_as_a_finding",
    "test_a_real_event_runs_clean",
    "test_missing_sites_and_columns_are_not_errors",
    "test_the_callers_tables_come_back_untouched",
    "test_naive_stamps_are_read_as_utc",
    "test_a_table_not_indexed_by_time_is_refused",
    "test_scores_agree_with_findings_at_a_scale_of_one",
    "test_scores_are_well_formed",
    "test_a_higher_line_never_notices_more",
    "test_left_out_sites_never_appear",
)


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    """Crimson Parker loaded from a folder holding only the files it says it needs."""
    from strawberrywatch.serving.crimson_parker import CrimsonParkerDetector

    bare = tmp_path_factory.mktemp("crimson_parker")
    for name in CrimsonParkerDetector.FILES:
        source = paths.model_dir("crimson_parker") / name
        if not source.exists():
            pytest.skip(f"no {name} in checkpoints/crimson_parker/")
        shutil.copy(source, bare / name)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("STRAWBERRYWATCH_CHECKPOINTS_DIR", str(bare / "not_here"))
        return CrimsonParkerDetector.load(bare)


@pytest.mark.parametrize("check", CONTRACT)
def test_meets_the_serving_contract(check, detector):
    from tests import test_serving_conformance as conformance

    getattr(conformance, check)(detector)


def test_storms_come_from_depth_not_weather(detector):
    """No weather feed, and no rain gate on top of a model that already allows for storms."""
    assert detector.wants_weather is False
    assert "rain" in detector.BUILTIN_SUPPORT
