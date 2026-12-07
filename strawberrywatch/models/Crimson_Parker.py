from __future__ import annotations

import math

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri_exp
from scipy.stats import norm

RULES = ("network_range", "anomaly_state")
RULE_WORDS = {
    "network_range": "a reading outside the range the rest of the creek predicts",
    "anomaly_state": "a run of readings that looks like a fault or a spill",
}

# Depth isn't scored here. It's an input, and Water Strider judges the depth probes
VARIABLES = ("conductivity", "temperature")
# Storms dilute conductivity by a share of what's there, so it's modelled as a log
LOGGED = ("conductivity",)

STEPS_PER_DAY = 96
Q_TOTAL = 1e-4

PARAMS = {
    # Scored an hour ahead. A step change stays in an hour-ahead residual for four
    # readings, so two readings can agree on it, and a one reading glitch can't
    "horizon_steps": 4,
    # Daily cycle terms, as sine and cosine pairs of the Pacific clock. One pair
    # is enough with phi near 1, since the AR term carries the rest
    "harmonics": 1,
    # Depth under this many mm is logged as this, so a dry probe can't go to minus infinity
    "depth_floor": 1.0,
    # A storm is depth above the lowest of the past day. The live check only has two days
    "baseflow_hours": 24,
    # The storm signal is the median rise over this many core sites, so one probe can't call a storm
    "storm_min_sites": 3,
    # Readings a month's first fit puts outside its 95% predictive interval are left
    # out and the month refitted, so the fit describes the creek and not its outliers
    "refit_z": 1.96,
    # A site whose leave-one-out score passes this is dropped from its neighbours'
    # conditioning set for that step, so one broken probe can't drag the others with it
    "removal_z": 6.0,
    "max_removals": 2,
    # Posterior draws kept in the calibration file. The predictive is a mixture over them
    "draws": 100,
    "warmup": 300,
    "samples": 300,
    "chains": 2,
    # Caps a NUTS step at 256 leapfrogs. An unidentified range (a sill near zero)
    # otherwise sends a few iterations to the default 1024
    "max_tree_depth": 8,
    # NumPyro's default is 0.8. Higher takes smaller steps and diverges less
    "target_accept": 0.9,
    "seed": 0,
}

# Upper ends of the flat priors, in the response's standardized units
SILL_MAX = 100.0
STORM_MAX = 50.0
BETA_SD = 1000.0
# How far up a range can go, as a multiple of the network's longest stream distance
RANGE_FACTOR = 4.0


# The stream network


def network(inventory, sites, reach=None):
    """
    Stream distances and flow relations between sites, from the inventory's flow graph.

    reach is {(upstream, downstream): metres} along the channel. If any edge the
    sites use is missing, every edge counts as 1 and the unit is "edges", since
    mixing metres with guesses would be worse than either. Two sites are flow
    connected when one is downstream of the other (h apart), and unconnected
    when they only meet further down (a and b above the junction).
    """
    reach = dict(reach or {})
    chains = {s: [s, *inventory.downstream_chain(s)] for s in sites}
    used = {(c[i], c[i + 1]) for c in chains.values() for i in range(len(c) - 1)}
    metres = bool(used) and all(edge in reach for edge in used)
    length = {edge: (float(reach[edge]) if metres else 1.0) for edge in used}

    def to_end(chain):
        return np.cumsum([0.0] + [length[(chain[i], chain[i + 1])] for i in range(len(chain) - 1)])

    along = {s: dict(zip(chains[s], to_end(chains[s]), strict=True)) for s in sites}
    n = len(sites)
    h, a, b = (np.zeros((n, n)) for _ in range(3))
    connected = np.eye(n)
    unconnected = np.zeros((n, n))
    for i, si in enumerate(sites):
        for j, sj in enumerate(sites):
            if i == j:
                continue
            if sj in along[si]:
                connected[i, j] = 1.0
                h[i, j] = along[si][sj]
            elif si in along[sj]:
                connected[i, j] = 1.0
                h[i, j] = along[sj][si]
            else:
                junction = next((x for x in chains[si] if x in along[sj]), None)
                # Separate networks (a control site) share nothing at all
                if junction is not None:
                    unconnected[i, j] = 1.0
                    a[i, j], b[i, j] = along[si][junction], along[sj][junction]
    longest = float(max(h.max(), (a + b).max(), 1.0))
    return {
        "sites": list(sites),
        "h": h,
        "a": a,
        "b": b,
        "connected": connected,
        "unconnected": unconnected,
        "max_range": RANGE_FACTOR * longest,
        "unit": "metres" if metres else "edges",
    }


def covariance(sill, range_, nugget, net, xp=np):
    """
    Exponential tail-down plus nugget. Tail-down links sites on the same fork by
    the stream distance between them, and sites on different forks by how far
    each is above where they meet. The sill and nugget are standard deviations,
    as the priors are.

    No tail-up term. Tail-up only links sites on the same flow path, and there
    it has the same form as tail-down, so with both in the sampler can't tell
    them apart and the chains disagree.
    """
    through = xp.exp(-3.0 * net["h"] / range_) * net["connected"]
    across = xp.exp(-3.0 * (net["a"] + net["b"]) / range_) * net["unconnected"]
    return sill**2 * (through + across) + nugget**2 * xp.eye(len(net["sites"]))


# Parameters, as one unconstrained vector so a posterior can become the next prior


def n_params(n_sites, n_features):
    return n_sites * n_features + n_sites + 4


def _log_sigmoid(u, xp):
    return -xp.logaddexp(0.0, -u)


def _sigmoid(u, xp):
    return xp.exp(_log_sigmoid(u, xp))


def constrain(u, n_sites, n_features, max_range, xp=np):
    """The unconstrained vector (or a stack of them) as named model parameters."""
    k = n_sites * n_features
    beta = u[..., :k].reshape(u.shape[:-1] + (n_sites, n_features))
    phi = xp.tanh(u[..., k : k + n_sites])
    rest = u[..., k + n_sites :]
    return {
        "beta": beta,
        "phi": phi,
        "sill": SILL_MAX * _sigmoid(rest[..., 0], xp),
        "range": max_range * _sigmoid(rest[..., 1], xp),
        "nugget": SILL_MAX * _sigmoid(rest[..., 2], xp),
        "storm": 1.0 + (STORM_MAX - 1.0) * _sigmoid(rest[..., 3], xp),
    }


def log_prior(psi, n_sites, xp=np):
    """
    The flat priors on the constrained scale, written on the unconstrained one:
    each phi uniform on (-1, 1), the sill, nugget and range uniform up to their
    caps, the storm multiplier uniform on (1, 50). Only the Jacobians are left
    once the constants drop out. The regression terms' Normal(0, 1000) prior is
    in collapsed_likelihood(), since they're integrated out there.
    """
    phi_u = psi[..., :n_sites]
    # log(1 - tanh(u)^2), written so a large u doesn't round to log(0)
    lp = xp.sum(2.0 * (math.log(2.0) - phi_u - xp.logaddexp(0.0, -2.0 * phi_u)), axis=-1)
    rest = psi[..., n_sites:]
    return lp + xp.sum(_log_sigmoid(rest, xp) + _log_sigmoid(-rest, xp), axis=-1)


# Inputs


def transform(variable, values):
    """The response on the scale it's modelled on. Conductivity at or under zero isn't creek water."""
    values = np.asarray(values, dtype=float)
    if variable in LOGGED:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(values > 0, np.log(values), np.nan)
    return values


def scaling(variable, y, fit):
    """
    Each site's centre and step size on the fit steps: the median, and the
    scaled MAD of one step changes, floored at the probe's resolution. The
    sills are shared across sites, so sites have to be on the same footing for
    how much they move in fifteen minutes. Temperature mostly doesn't move at
    all in fifteen minutes, which without the floor makes its MAD zero.
    """
    from strawberrywatch.models.Water_Strider import RESOLUTION

    centre = np.nanmedian(np.where(fit, y, np.nan), axis=0)
    steps = np.where(fit[1:] & fit[:-1], np.diff(y, axis=0), np.nan)
    with np.errstate(all="ignore"):
        mad = np.nanmedian(np.abs(steps - np.nanmedian(steps, axis=0)), axis=0) * 1.4826
    floor = RESOLUTION[variable]
    if variable in LOGGED:
        # One unit at the site's usual level, on the log scale
        floor = floor / np.exp(centre)
    return centre, np.fmax(mad, floor)


def storm_signal(depth, core, params=PARAMS):
    """
    How far log depth sits above its lowest of the past baseflow_hours, as the
    median across core sites. NaN where fewer than storm_min_sites report. A spill
    or a fouled probe at one or two sites doesn't move the median, rain does.
    """
    logged = np.log(depth[core].clip(lower=params["depth_floor"]))
    window = f"{int(params['baseflow_hours'])}h"
    low = logged.rolling(window, min_periods=int(params["baseflow_hours"]) * 2).min()
    rise = logged - low
    enough = rise.notna().sum(axis=1) >= int(params["storm_min_sites"])
    return rise.median(axis=1).where(enough)


def storm_state(signal, hmm):
    """1 where the storm HMM, filtered up to that step, says it's storming, else 0."""
    return (filter_log_odds(signal, hmm) > 0.0).astype(float)


def design(index, rise, storm, n_sites, params=PARAMS):
    """
    Regressors per step, the same for every site (each site has its own
    coefficients): intercept, the creek-wide depth rise from storm_signal(),
    the storm state and the daily cycle. NaN where the rise is unknown, which
    keeps the step out of the fit and out of scoring.

    It's the creek-wide rise and not each site's own depth on purpose. A
    hydrant break raises one site's depth and dilutes its conductivity just as
    rain does, and with its own depth in the mean the model would explain it away.
    """
    rise = np.asarray(rise, dtype=float)
    local = index.tz_convert("America/Los_Angeles")
    hours = (local.hour + local.minute / 60.0).to_numpy(dtype=float)
    columns = [np.ones(rise.size), rise, np.asarray(storm, dtype=float)]
    for k in range(1, int(params["harmonics"]) + 1):
        angle = 2.0 * np.pi * k * hours / 24.0
        columns += [np.sin(angle), np.cos(angle)]
    x = np.repeat(np.stack(columns, axis=-1)[:, None, :], n_sites, axis=1)
    x[~np.isfinite(rise)] = np.nan
    return x


# Hidden Markov models: one for storms across the creek, one per sensor on its residuals


def _runs(x):
    """The unbroken stretches of finite values, as index arrays of two or more."""
    finite = np.isfinite(x)
    breaks = np.flatnonzero(np.diff(finite.astype(int)) != 0) + 1
    runs = [r for r in np.split(np.arange(x.size), breaks) if finite[r[0]] and r.size > 1]
    if not runs:
        raise ValueError("no unbroken stretch to fit an HMM on")
    return runs


def _as_dict(model, watched):
    return {
        "start": model.startprob_.tolist(),
        "transition": model.transmat_.tolist(),
        "mean": model.means_[:, 0].tolist(),
        "var": model.covars_[:, 0, 0].tolist(),
        "watched": int(watched),
    }


def fit_storm_hmm(signal, seed=0):
    """A two state Gaussian HMM on the creek-wide depth rise. The state with the higher mean is the storm."""
    from hmmlearn.hmm import GaussianHMM

    x = np.asarray(signal, dtype=float)
    runs = _runs(x)
    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=seed)
    model.fit(np.concatenate([x[r] for r in runs])[:, None], lengths=[r.size for r in runs])
    return _as_dict(model, np.argmax(model.means_[:, 0]))


def fit_residual_hmm(signed, seed=0):
    """
    A two state HMM on one sensor's signed z, normal and anomalous. Both are
    centred on zero. The normal state is the model's own predictive, N(0, 1),
    and stays fixed. The anomalous state's variance is the median square of the
    z values outside 1.96, at least 4, and also stays fixed. A median, so a few
    wild readings can't make it so wide that a sustained run never reaches it. Only the start and
    the transitions are fitted. Left free, EM let a handful of identical outliers
    become a state of their own and called everything else anomalous.
    """
    from hmmlearn.hmm import GaussianHMM

    x = np.asarray(signed, dtype=float)
    runs = _runs(x)
    tails = x[np.isfinite(x) & (np.abs(x) > 1.96)]
    wide = max(4.0, float(np.median(tails**2))) if tails.size else 4.0
    model = GaussianHMM(
        n_components=2,
        covariance_type="diag",
        n_iter=200,
        random_state=seed,
        params="st",
        init_params="st",
    )
    model.means_ = np.zeros((2, 1))
    model.covars_ = np.array([[1.0], [wide]])
    model.fit(np.concatenate([x[r] for r in runs])[:, None], lengths=[r.size for r in runs])
    return _as_dict(model, 1)


def filter_log_odds(series, hmm):
    """
    Log odds of the watched state given everything up to each step, never after.
    A missing step carries the belief forward through the transitions only.
    """
    x = np.asarray(series, dtype=float)
    # A fitted HMM can put exactly zero on a start or a transition. log(0) is -inf,
    # which logsumexp handles, so the warning is noise
    with np.errstate(divide="ignore"):
        log_t = np.log(np.asarray(hmm["transition"]))
        belief = np.log(np.asarray(hmm["start"]))
    mean, sd = np.asarray(hmm["mean"]), np.sqrt(np.asarray(hmm["var"]))
    watched, other = hmm["watched"], 1 - hmm["watched"]
    out = np.empty(x.size)
    for i, value in enumerate(x):
        if i:
            belief = logsumexp(belief[:, None] + log_t, axis=0)
        if np.isfinite(value):
            belief = belief + norm.logpdf(value, mean, sd)
        belief = belief - logsumexp(belief)
        out[i] = belief[watched] - belief[other]
    return out


# Scoring


def draws_of(posterior, n_sites, n_features, net):
    """The stored draws as arrays, plus each draw's covariance."""
    u = np.asarray(posterior, dtype=float)
    theta = constrain(u, n_sites, n_features, net["max_range"])
    theta["cov"] = np.stack(
        [
            covariance(theta["sill"][d], theta["range"][d], theta["nugget"][d], net)
            for d in range(u.shape[0])
        ]
    )
    return theta


def residuals(y, x, theta, horizon):
    """
    Each draw's horizon-step residual and the covariance it has under the model.
    The mean carries phi to the power horizon. The covariance adds up the shocks
    in between, which for a diagonal transition is a geometric sum per pair.
    """
    level = np.einsum("tsp,dsp->dts", np.nan_to_num(x), theta["beta"])
    before_y = np.full_like(y, np.nan)
    before_y[horizon:] = y[:-horizon]
    before_level = np.full_like(level, np.nan)
    before_level[:, horizon:] = level[:, :-horizon]
    carry = theta["phi"][:, None, :] ** horizon
    resid = y[None] - level - carry * (before_y[None] - before_level)
    valid = np.isfinite(y) & np.isfinite(before_y) & np.isfinite(x).all(axis=-1)
    valid[horizon:] &= np.isfinite(x[:-horizon]).all(axis=-1)
    valid[:horizon] = False
    pair = theta["phi"][:, :, None] * theta["phi"][:, None, :]
    if horizon == 1:
        grow = np.ones_like(pair)
    else:
        near_one = np.abs(1.0 - pair) < 1e-9
        grow = np.where(
            near_one, horizon, (1.0 - pair**horizon) / np.where(near_one, 1.0, 1.0 - pair)
        )
    return np.where(valid[None], resid, 0.0), theta["cov"] * grow, valid


def _codes(mask):
    return mask.astype(np.int64) @ (1 << np.arange(mask.shape[1], dtype=np.int64))


def _leave_one_out(resid, cov, scale, members):
    """
    Standardized leave-one-out residuals of every member site given the other
    members, per draw: (Q r)_s / sqrt(c Q_ss) with Q the members' precision.
    resid is (draws, steps, sites), scale (draws, steps), members a boolean over sites.
    """
    idx = np.flatnonzero(members)
    q = np.linalg.inv(cov[:, idx][:, :, idx])
    num = np.einsum("dij,dnj->dni", q, resid[:, :, idx])
    diag = np.diagonal(q, axis1=1, axis2=2)
    return idx, num / np.sqrt(scale[:, :, None] * diag[:, None, :])


def _mixture(z):
    """
    One z per step from the draws' z values: the two sided tail probability of
    the posterior predictive, averaged over draws, turned back into a z.
    """
    log_tail = logsumexp(math.log(2.0) + log_ndtr(-np.abs(z)), axis=0) - math.log(z.shape[0])
    return -ndtri_exp(np.minimum(log_tail, 0.0) - math.log(2.0))


def network_z(y, x, storm, theta, core, horizon, params=PARAMS, chunk=2000):
    """
    Each sensor's reading against the posterior predictive given its own past
    and the core sites' readings at the same step. Returns (z, signed z), both
    (steps, sites), NaN where a step couldn't be judged. Done in chunks of
    steps so a year of history fits in memory.
    """
    z = np.full(y.shape, np.nan)
    signed = np.full(y.shape, np.nan)
    for lo in range(0, y.shape[0], chunk):
        hi = min(y.shape[0], lo + chunk)
        start = max(0, lo - horizon)
        a, b = _network_z(y[start:hi], x[start:hi], storm[start:hi], theta, core, horizon, params)
        z[lo:hi], signed[lo:hi] = a[lo - start :], b[lo - start :]
    return z, signed


def _network_z(y, x, storm, theta, core, horizon, params):
    """
    One chunk of network_z(). Core sites only lean on core sites. A legacy site
    leans on the core sites but they never lean on it, so nothing at a core site
    depends on a sensor we can't repair.
    """
    resid, cov, valid = residuals(y, x, theta, horizon)
    scale = 1.0 + (theta["storm"][:, None] ** 2 - 1.0) * np.nan_to_num(storm)[None, :]
    t, s = y.shape
    z = np.full((t, s), np.nan)
    signed = np.full((t, s), np.nan)
    core = np.asarray(core, dtype=bool)
    members = valid & core[None]
    removals = 0
    pending = np.flatnonzero(members.sum(axis=1) >= 1)
    while pending.size:
        codes = _codes(members[pending])
        for code in np.unique(codes):
            steps = pending[codes == code]
            group = members[steps[0]]
            if group.sum() == 1:
                only = np.flatnonzero(group)[0]
                draws = resid[:, steps, only] / np.sqrt(
                    scale[:, steps] * cov[:, only, only][:, None]
                )
                z[steps, only] = _mixture(draws)
                signed[steps, only] = np.sign(np.median(draws, axis=0)) * z[steps, only]
                continue
            idx, draws = _leave_one_out(resid[:, steps], cov, scale[:, steps], group)
            # A site dropped on an earlier pass keeps the score it got then
            z[np.ix_(steps, idx)] = _mixture(draws)
            signed[np.ix_(steps, idx)] = np.sign(np.median(draws, axis=0)) * z[np.ix_(steps, idx)]
        if removals >= int(params["max_removals"]):
            break
        worst = np.where(members[pending], z[pending], -np.inf)
        drop = (worst.max(axis=1) > params["removal_z"]) & (members[pending].sum(axis=1) >= 3)
        pending = pending[drop]
        members[pending, worst[drop].argmax(axis=1)] = False
        removals += 1
    for site in np.flatnonzero(~core):
        steps = np.flatnonzero(valid[:, site])
        if steps.size == 0:
            continue
        # The core sites left after the removals, so a broken core probe doesn't reach it either
        lean = members[steps].copy()
        lean[:, site] = True
        codes = _codes(lean)
        for code in np.unique(codes):
            these = steps[codes == code]
            idx, draws = _leave_one_out(
                resid[:, these], cov, scale[:, these], lean[codes == code][0]
            )
            col = int(np.flatnonzero(idx == site)[0])
            z[these, site] = _mixture(draws[:, :, col])
            signed[these, site] = np.sign(np.median(draws[:, :, col], axis=0)) * z[these, site]
    return z, signed


def corroborated(z):
    """A step counts only as far as the reading before it agrees, the same rule Water Strider's spike test uses."""
    before = np.vstack([np.full((1, z.shape[1]), np.nan), z[:-1]])
    return np.fmin(z, before)


def score(y, x, storm, theta, core, residual_hmms, params=PARAMS):
    """
    Both rules' statistics, (steps, sites) each. network_range is the hour-ahead
    z, corroborated. anomaly_state is anomaly_odds() on the fifteen minute ahead
    signed z. Returns (statistics, signed z), the signed z being what the
    residual HMMs are fitted on.
    """
    z_h, _ = network_z(y, x, storm, theta, core, int(params["horizon_steps"]), params)
    _, signed = network_z(y, x, storm, theta, core, 1, params)
    state = np.full_like(signed, np.nan)
    for j, hmm in enumerate(residual_hmms):
        if hmm is not None:
            state[:, j] = anomaly_odds(signed[:, j], hmm)
    return {"network_range": corroborated(z_h), "anomaly_state": state}, signed


def anomaly_odds(signed, hmm):
    """
    The residual HMM's log odds for its anomalous state, floored at zero. Below even
    odds there's nothing to score, and a statistic that can't go negative keeps
    a scaled threshold meaning higher is stricter.
    """
    odds = np.maximum(filter_log_odds(signed, hmm), 0.0)
    return np.where(np.isfinite(signed), odds, np.nan)


# Fitting


def sufficient(y, x, storm, keep):
    """
    The batch's one-step transitions boiled down to sums, per group of steps that
    share which sites reported and whether it was storming. The likelihood needs
    nothing else, so a gradient costs the same for a month as for a year. A site
    missing at a step is zeroed here and dropped from that group's Gaussian in
    collapsed_likelihood(), never filled.
    """
    ok = np.isfinite(y[1:]) & np.isfinite(y[:-1]) & keep[1:] & keep[:-1]
    ok &= np.isfinite(x[1:]).all(axis=-1) & np.isfinite(x[:-1]).all(axis=-1)
    rows = np.flatnonzero(ok.any(axis=1))
    if rows.size < 2:
        raise ValueError("no usable transitions in this batch")
    ok = ok[rows]
    ys = {"n": np.where(ok, y[1:][rows], 0.0), "b": np.where(ok, y[:-1][rows], 0.0)}
    xs = {
        "n": np.where(ok[..., None], x[1:][rows], 0.0),
        "b": np.where(ok[..., None], x[:-1][rows], 0.0),
    }
    wet = np.asarray(storm, dtype=float)[1:][rows] > 0.5
    groups, of = np.unique(_codes(ok) * 2 + wet, return_inverse=True)
    n_sites = y.shape[1]
    out = {
        "patterns": (((groups // 2)[:, None] >> np.arange(n_sites)) & 1).astype(float),
        "wet": (groups % 2).astype(float),
        "steps": np.bincount(of).astype(float),
        "count": np.bincount(of, weights=ok.sum(axis=1)).astype(float),
    }
    for a in "nb":
        for b in "nb":
            parts = {"yy": [], "xy": [], "xx": []}
            for g in range(groups.size):
                sel = of == g
                parts["yy"].append(np.einsum("ts,tr->sr", ys[a][sel], ys[b][sel]))
                parts["xy"].append(np.einsum("tsp,tr->spr", xs[a][sel], ys[b][sel]))
                parts["xx"].append(np.einsum("tsp,trq->sprq", xs[a][sel], xs[b][sel]))
            for name, stack in parts.items():
                out[f"{name}_{a}{b}"] = np.stack(stack)
    return out


def flat_beta_prior(n_sites, n_features):
    """Normal(0, 1000) on every regression term, as (mean, precision)."""
    k = n_sites * n_features
    return np.zeros(k), np.eye(k) / BETA_SD**2


def collapsed_likelihood(psi, stats, net, n_features, beta_prior, xp=np):
    """
    The VAR(1) likelihood of a batch with the regression terms integrated out
    against their Gaussian prior. Given phi the residual is linear in beta, so
    the integral is exact and NUTS only has to move phi, the covariance and the
    storm multiplier. Every sum over steps comes out of sufficient(), with phi
    put back in by expanding (now - phi * before) in each product. Returns
    (log likelihood, beta's conditional mean, Cholesky factor of its precision).
    """
    n_sites = stats["patterns"].shape[1]
    k = n_sites * n_features
    phi = xp.tanh(psi[:n_sites])
    rest = psi[n_sites:]
    cov = covariance(
        SILL_MAX * _sigmoid(rest[0], xp),
        net["max_range"] * _sigmoid(rest[1], xp),
        SILL_MAX * _sigmoid(rest[2], xp),
        net,
        xp=xp,
    )
    storm = 1.0 + (STORM_MAX - 1.0) * _sigmoid(rest[3], xp)
    p = stats["patterns"]
    both = p[:, :, None] * p[:, None, :]
    blocks = cov[None] * both + xp.eye(n_sites)[None] * (1.0 - p)[:, None, :]
    half_logdet = 0.5 * xp.linalg.slogdet(blocks)[1]
    scale = 1.0 + (storm**2 - 1.0) * stats["wet"]
    w = xp.linalg.inv(blocks) * both / scale[:, None, None]

    s_, r_ = phi[:, None], phi[None, :]
    yy = stats["yy_nn"] - r_ * stats["yy_nb"] - s_ * stats["yy_bn"] + s_ * r_ * stats["yy_bb"]
    s_, r_ = phi[:, None, None], phi[None, None, :]
    xy = stats["xy_nn"] - r_ * stats["xy_nb"] - s_ * stats["xy_bn"] + s_ * r_ * stats["xy_bb"]
    s_, r_ = phi[:, None, None, None], phi[None, None, :, None]
    xx = stats["xx_nn"] - r_ * stats["xx_nb"] - s_ * stats["xx_bn"] + s_ * r_ * stats["xx_bb"]

    quad = xp.sum(w * yy)
    linear = xp.einsum("gsr,gspr->sp", w, xy).reshape(k)
    gram = xp.einsum("gsr,gsprq->sprq", w, xx).reshape(k, k)
    mean0, precision0 = beta_prior
    total = gram + precision0
    shift = linear + precision0 @ mean0
    chol = xp.linalg.cholesky(total)
    centre = xp.linalg.solve(total, shift)
    ll = xp.sum(
        -0.5 * stats["count"] * xp.log(2.0 * math.pi * scale) - stats["steps"] * half_logdet
    )
    ll = ll - 0.5 * quad + 0.5 * shift @ centre - 0.5 * mean0 @ precision0 @ mean0
    ll = ll + 0.5 * xp.linalg.slogdet(precision0)[1] - xp.sum(xp.log(xp.diagonal(chol)))
    return ll, centre, chol


def fit_batch(y, x, storm, keep, net, prior=None, params=PARAMS):
    """
    NUTS on one batch. prior is None for the flat priors, or the previous
    batch's posterior from carry_forward(). Returns (draws, diagnostics), the
    draws as (samples, parameters) on the unconstrained scale, regression terms
    included.
    """
    import jax
    import numpyro
    import numpyro.distributions as dist
    from numpyro.diagnostics import split_gelman_rubin
    from numpyro.infer import MCMC, NUTS, init_to_value

    numpyro.enable_x64()
    jnp = jax.numpy
    n_sites, n_features = y.shape[1], x.shape[2]
    k = n_sites * n_features
    stats = sufficient(y, x, storm, keep)
    jstats = {key: jnp.asarray(v) for key, v in stats.items()}
    jnet = {key: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for key, v in net.items()}
    beta_prior = flat_beta_prior(n_sites, n_features) if prior is None else prior["beta"]
    jbeta = tuple(jnp.asarray(v) for v in beta_prior)

    def log_posterior(psi):
        if prior is None:
            lp = log_prior(psi, n_sites, xp=jnp)
        else:
            lp = dist.MultivariateNormal(*prior["psi"]).log_prob(psi)
        return lp + collapsed_likelihood(psi, jstats, jnet, n_features, jbeta, xp=jnp)[0]

    def model():
        psi = numpyro.sample(
            "psi", dist.ImproperUniform(dist.constraints.real_vector, (), (n_sites + 4,))
        )
        numpyro.factor("posterior", log_posterior(psi))

    # Chains start at the posterior mode. From a generic start, warmup spends most of
    # its steps just finding where phi sits, which on this creek is close to 1
    start = prior["psi"][0] if prior is not None else _default_start(n_sites, net)
    start = _mode(log_posterior, start)
    kernel = NUTS(
        model,
        dense_mass=True,
        max_tree_depth=int(params["max_tree_depth"]),
        target_accept_prob=float(params["target_accept"]),
        init_strategy=init_to_value(values={"psi": jnp.asarray(start)}),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=int(params["warmup"]),
        num_samples=int(params["samples"]),
        num_chains=int(params["chains"]),
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(int(params["seed"])), extra_fields=("diverging",))
    by_chain = np.asarray(mcmc.get_samples(group_by_chain=True)["psi"])
    psi = by_chain.reshape(-1, by_chain.shape[-1])
    rhat = float(np.max(split_gelman_rubin(by_chain))) if by_chain.shape[0] > 1 else None
    # The regression terms, drawn from their exact conditional given each psi draw
    rng = np.random.default_rng(int(params["seed"]))
    betas = np.empty((psi.shape[0], k))
    for i, row in enumerate(psi):
        _, centre, chol = collapsed_likelihood(row, stats, net, n_features, beta_prior)
        betas[i] = centre + np.linalg.solve(chol.T, rng.standard_normal(k))
    diagnostics = {
        "transitions": int(stats["steps"].sum()),
        "divergences": int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum()),
        "max_rhat": rhat,
    }
    return np.hstack([betas, psi]), diagnostics


def _mode(log_posterior, start):
    """The posterior mode by L-BFGS from start, or start itself if the search goes nowhere finite."""
    import jax
    from scipy.optimize import minimize

    loss = jax.jit(jax.value_and_grad(lambda q: -log_posterior(q)))

    def objective(q):
        value, grad = loss(q)
        return float(value), np.asarray(grad, dtype=float)

    found = minimize(objective, np.asarray(start, dtype=float), jac=True, method="L-BFGS-B")
    return found.x if np.all(np.isfinite(found.x)) and np.isfinite(found.fun) else np.asarray(start)


def _default_start(n_sites, net):
    """Where the first batch's chains start, on the unconstrained scale, regression terms left out."""

    def logit(value, top):
        share = value / top
        return math.log(share) - math.log1p(-share)

    return np.concatenate(
        [
            np.full(n_sites, np.arctanh(0.9)),
            [
                logit(0.5, SILL_MAX),
                logit(net["max_range"] / 4, net["max_range"]),
                logit(0.5, SILL_MAX),
                logit(1.0, STORM_MAX - 1.0),
            ],
        ]
    )


def carry_forward(draws, n_sites, n_features):
    """
    The next batch's prior from this batch's draws: a Gaussian on the regression
    terms and another on the rest, each matched to the draws. Splitting the two
    keeps the regression terms integrable in collapsed_likelihood().
    """
    k = n_sites * n_features

    def matched(part):
        cov = np.atleast_2d(np.cov(part, rowvar=False))
        return part.mean(axis=0), cov + 1e-8 * np.eye(cov.shape[0])

    beta_mean, beta_cov = matched(draws[:, :k])
    return {"beta": (beta_mean, np.linalg.inv(beta_cov)), "psi": matched(draws[:, k:])}


def thin(draws, n, seed=0):
    """n draws spread across the samples, for the calibration file."""
    if draws.shape[0] <= n:
        return draws
    pick = np.random.default_rng(seed).choice(draws.shape[0], n, replace=False)
    return draws[np.sort(pick)]


def per_test(q_total):
    return float(q_total) / len(RULES)
