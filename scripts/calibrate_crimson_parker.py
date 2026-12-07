"""
Builds crimson_parker_calibration.json from the archive in data/raw_data.

    python scripts/calibrate_crimson_parker.py
    python scripts/calibrate_crimson_parker.py --out /some/folder --reach reach.json

Same span, month split and false alarm budget as Water Strider, so the two are
judged on the same held-back months. Rainy steps are fitted and calibrated too,
since storms are part of this model. Only the labelled event windows are left out.

The posterior is sampled one fit month at a time, oldest first, each month
starting from the posterior of the month before. Readings outside a month's own
95% predictive interval are left out and that month is fitted again before
carrying on.

--reach is a JSON file of channel lengths in metres, {"upstream>downstream": m}.
Without one, or with an edge missing, distances count edges.

Writes to checkpoints/crimson_parker/ by default. Needs numpyro and hmmlearn,
which serving doesn't.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import calibrate_water_strider as cw  # noqa: E402

from strawberrywatch.models import Crimson_Parker as cpm  # noqa: E402
from strawberrywatch.models import Water_Strider as wsm  # noqa: E402
from strawberrywatch.preprocessing import node_windows as nw  # noqa: E402

# A sensor needs this many clean days in the fit months to get thresholds, same as Water Strider
MIN_CLEAN_DAYS = 14
# A fit month with fewer usable days than this is skipped rather than fitted on scraps
MIN_BATCH_DAYS = 7


def column(tables, inventory, site, variable, grid):
    """One sensor on the grid, NaN before its probe went in."""
    frame = tables.get(site)
    if frame is None or variable not in frame.columns:
        return pd.Series(np.nan, index=grid)
    values = frame[variable]
    sensor = inventory.site(site).sensor_for(variable)
    if sensor is not None and sensor.install is not None:
        installed = pd.Timestamp(sensor.install)
        installed = installed.tz_localize("UTC") if installed.tz is None else installed
        values = values[values.index >= installed]
    values = values[(values.index >= grid[0]) & (values.index <= grid[-1])]
    if values.dropna().empty:
        return pd.Series(np.nan, index=grid)
    return wsm.on_grid(values).reindex(grid)


def outside_events(index):
    """True outside every labelled event window. Rain stays in."""
    clean = np.ones(len(index), dtype=bool)
    for lo, hi in nw.EVENT_SPANS:
        clean &= ~((index >= pd.Timestamp(lo, tz="UTC")) & (index < pd.Timestamp(hi, tz="UTC")))
    return clean


def wet_steps(index, rain):
    """Where RainGate would raise Water Strider's bar, the same rain steps its reports use."""
    from strawberrywatch.anomalies.rain_gate import RainGate

    wet = rain.reindex(index).fillna(0.0).to_numpy(dtype=float)
    lines = RainGate(base_threshold=1.0).multipliers(wet, index.tz_localize(None).to_numpy())
    return lines > 1.0 + 1e-9


def fit_posterior(y, x, storm, fit, index, net, core, params, log=print):
    """
    The recursive fit, one fit month at a time. Returns (the last month's
    draws, one record per month).
    """
    n_sites, n_features = y.shape[1], x.shape[2]
    month_of = index.strftime("%Y-%m")
    prior, draws, record = None, None, []
    for month in sorted(set(month_of[fit])):
        rows = fit & (month_of == month)
        keep = np.repeat(rows[:, None], n_sites, axis=1)
        days = rows.sum() / cpm.STEPS_PER_DAY
        if days < MIN_BATCH_DAYS:
            record.append({"month": month, "skipped": f"only {days:.1f} clean days"})
            continue
        began = time.time()
        try:
            batch, info = cpm.fit_batch(y, x, storm, keep, net, prior, params)
        except ValueError as exc:
            record.append({"month": month, "skipped": str(exc)})
            continue
        theta = cpm.draws_of(cpm.thin(batch, int(params["draws"])), n_sites, n_features, net)
        span = np.flatnonzero(rows)
        lo, hi = max(0, span[0] - 1), span[-1] + 1
        _, signed = cpm.network_z(y[lo:hi], x[lo:hi], storm[lo:hi], theta, core, 1, params)
        flagged = np.zeros_like(keep)
        flagged[lo:hi] = np.abs(np.nan_to_num(signed, nan=0.0)) > params["refit_z"]
        flagged &= keep
        left_out = int(flagged.sum())
        if left_out:
            batch, info = cpm.fit_batch(y, x, storm, keep & ~flagged, net, prior, params)
        draws = batch
        prior = cpm.carry_forward(draws, n_sites, n_features)
        info = {"month": month, "left_out": left_out, **info, "seconds": round(time.time() - began)}
        record.append(info)
        log(
            f"    {month}: {info['transitions']} transitions, {left_out} readings left out, "
            f"{info['divergences']} divergences, largest r-hat {info['max_rhat']}"
        )
    if draws is None:
        raise ValueError("no fit month had enough clean data")
    return draws, record


def tails_for(stats, fit, sites, eligible, gap):
    """
    Each eligible sensor's tail per test, its own where it has enough clusters,
    else one shared by the variable's other eligible sensors. Returns
    ({site: {rule: tail}}, skipped).
    """
    tails, skipped = {}, {}
    chosen = np.flatnonzero(eligible)
    for rule in cpm.RULES:
        thin = []
        for j in chosen:
            site = sites[j]
            try:
                tails.setdefault(site, {})[rule] = {
                    **wsm.fit_tail(stats[rule][:, j], fit[:, j], gap),
                    "pooled": False,
                }
            except ValueError:
                thin.append(j)
        if not thin:
            continue
        statistic, mask = wsm.pooled(
            [stats[rule][:, j] for j in chosen], [fit[:, j] for j in chosen], gap
        )
        try:
            shared = {**wsm.fit_tail(statistic, mask, gap), "pooled": True}
        except ValueError as exc:
            for j in thin:
                skipped[sites[j]] = f"{rule}: {exc}"
            continue
        for j in thin:
            tails.setdefault(sites[j], {})[rule] = dict(shared)
    return {
        s: t for s, t in tails.items() if len(t) == len(cpm.RULES) and s not in skipped
    }, skipped


def held_out(stats, tests, held, wet, sites, gap):
    """Alarms on the held-back months at the calibrated thresholds, all steps, wet steps and dry steps."""
    out = {name: {"alarms": 0, "steps": 0} for name in (*cpm.RULES, "any_test", "wet", "dry")}
    for j, site in enumerate(sites):
        if site not in tests:
            continue
        union = np.zeros(held.shape[0], dtype=bool)
        judged = held[:, j] & np.isfinite(stats["network_range"][:, j])
        for rule in cpm.RULES:
            statistic = stats[rule][:, j]
            over = (
                held[:, j] & np.isfinite(statistic) & (statistic > tests[site][rule]["threshold"])
            )
            out[rule]["alarms"] += cw.alarms(over, gap)
            out[rule]["steps"] += int((held[:, j] & np.isfinite(statistic)).sum())
            union |= over
        out["any_test"]["alarms"] += cw.alarms(union & judged, gap)
        out["any_test"]["steps"] += int(judged.sum())
        for name, part in (("wet", wet), ("dry", ~wet)):
            out[name]["alarms"] += cw.alarms(union & judged & part, gap)
            out[name]["steps"] += int((judged & part).sum())
    return out


def main(argv=None):
    from strawberrywatch import paths

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=cw.SPAN_START)
    parser.add_argument("--end", default=cw.SPAN_END)
    parser.add_argument("--q-total", type=float, default=cpm.Q_TOTAL)
    parser.add_argument("--variables", nargs="+", default=list(cpm.VARIABLES))
    parser.add_argument("--reach", default=None, help="JSON of channel lengths in metres")
    parser.add_argument("--warmup", type=int, default=cpm.PARAMS["warmup"])
    parser.add_argument("--samples", type=int, default=cpm.PARAMS["samples"])
    parser.add_argument("--chains", type=int, default=cpm.PARAMS["chains"])
    parser.add_argument(
        "--out", default=None, help="folder to write into, checkpoints/crimson_parker/ by default"
    )
    args = parser.parse_args(argv)

    began = time.time()
    params = {**cpm.PARAMS, "warmup": args.warmup, "samples": args.samples, "chains": args.chains}
    gap = int(wsm.PARAMS["decluster_steps"])
    q_test = cpm.per_test(args.q_total)
    start, end = (pd.Timestamp(d, tz="UTC") for d in (args.start, args.end))
    # A baseflow window before the first fitted step, so the storm signal is known there
    warm = start - pd.Timedelta(hours=float(params["baseflow_hours"]) + 1)
    inventory, tables, rain = cw.load(warm, end)
    grid = pd.date_range(warm, end, freq="15min", tz="UTC", inclusive="left")

    isolated = set(inventory.isolated())
    sites = [s for s in inventory.scored_sites() if s not in isolated]
    core = np.array([inventory.site(s).source != "balance_hydrologics" for s in sites])
    core_sites = [s for s, c in zip(sites, core, strict=True) if c]
    reach = {}
    if args.reach:
        for edge, metres in json.loads(Path(args.reach).read_text()).items():
            up, down = edge.split(">")
            reach[(up.strip(), down.strip())] = float(metres)
    net = cpm.network(inventory, sites, reach)
    print(f"{len(sites)} sites, {len(core_sites)} core, stream distances in {net['unit']}")

    clean = outside_events(grid)
    fit, held = cw.split(grid, clean, "blocked", start, start, end)
    wet = wet_steps(grid, rain)

    depth = pd.DataFrame({s: column(tables, inventory, s, "depth", grid) for s in sites})
    signal = cpm.storm_signal(depth, core_sites, params)
    storm_hmm = cpm.fit_storm_hmm(np.where(fit, signal.to_numpy(), np.nan))
    storm = cpm.storm_state(signal.to_numpy(), storm_hmm)
    x = cpm.design(grid, signal.to_numpy(), storm, len(sites), params)
    print(
        f"storm state on {storm[fit].mean():.1%} of fit steps and {storm[held].mean():.1%} of "
        f"held-back steps"
    )

    digest = hashlib.sha256()
    variables, skipped = {}, {}
    clean_days = dict.fromkeys(sites, 0.0)
    for variable in args.variables:
        print(f"{variable}:")
        raw = pd.DataFrame({s: column(tables, inventory, s, variable, grid) for s in sites})
        y = cpm.transform(variable, raw.to_numpy(dtype=float))
        fit2 = fit[:, None] & np.isfinite(y)
        centre, scale = cpm.scaling(variable, y, fit2)
        y = (y - centre) / scale
        digest.update(variable.encode())
        digest.update(np.nan_to_num(y[fit], nan=-1.0).tobytes())

        draws, batches = fit_posterior(y, x, storm, fit, grid, net, core, params)
        posterior = cpm.thin(draws, int(params["draws"]))
        theta = cpm.draws_of(posterior, len(sites), x.shape[2], net)
        stats, signed = cpm.score(y, x, storm, theta, core, [None] * len(sites), params)

        enough = fit2.sum(axis=0) >= MIN_CLEAN_DAYS * cpm.STEPS_PER_DAY
        for j, site in enumerate(sites):
            days = round(float(fit2[:, j].sum()) / cpm.STEPS_PER_DAY, 1)
            clean_days[site] = max(clean_days[site], days)
        residual_hmm = {}
        for j, site in enumerate(sites):
            if not enough[j]:
                residual_hmm[site] = None
                skipped[f"{site}.{variable}"] = "too few clean days in the fit months"
                continue
            residual_hmm[site] = cpm.fit_residual_hmm(np.where(fit, signed[:, j], np.nan))
            stats["anomaly_state"][:, j] = cpm.anomaly_odds(signed[:, j], residual_hmm[site])

        judged_fit = fit2 & enough[None]
        tests, thin = tails_for(stats, judged_fit, sites, enough, gap)
        skipped.update({f"{s}.{variable}": why for s, why in thin.items()})
        for site_tests in tests.values():
            for tail in site_tests.values():
                tail["threshold"] = wsm.threshold_for(tail, q_test)
        counts = held_out(stats, tests, held[:, None] & np.isfinite(y), wet, sites, gap)
        variables[variable] = {
            "sites": sites,
            "centre": [None if not np.isfinite(v) else float(v) for v in centre],
            "scale": [float(v) for v in scale],
            "n_features": int(x.shape[2]),
            "posterior": np.round(posterior, 6).tolist(),
            "batches": batches,
            "residual_hmm": residual_hmm,
            "tests": tests,
            "held_out": counts,
        }

    held_report = {}
    for name in (*cpm.RULES, "any_test", "wet", "dry"):
        alarms = sum(v["held_out"][name]["alarms"] for v in variables.values())
        steps = sum(v["held_out"][name]["steps"] for v in variables.values())
        allowed = 2 * (q_test if name in cpm.RULES else args.q_total)
        rate = alarms / steps if steps else None
        held_report[name] = {
            "alarms": alarms,
            "steps": steps,
            "rate": rate,
            "per_sensor_week": None if not steps else alarms / (steps / cpm.STEPS_PER_DAY / 7),
            "allowed": allowed,
            "passed": rate is not None and rate <= allowed,
        }

    calibration = {
        "model": "crimson_parker",
        "format_version": 1,
        "q_total": args.q_total,
        "q_per_test": q_test,
        "params": params,
        "span": [args.start, args.end],
        "split": "blocked",
        "fit_months": "even months",
        "held_out_months": "odd months",
        "alarms_are": "runs over the line, closer than decluster_steps counted as one",
        "rain": "rainy steps were fitted and calibrated, only labelled event windows were left out",
        "events_left_out": [list(span) for span in nw.EVENT_SPANS],
        "data_sha256": digest.hexdigest(),
        "made": time.strftime("%Y-%m-%d", time.gmtime()),
        "network": {
            "sites": sites,
            "unit": net["unit"],
            "max_range": net["max_range"],
            **{k: net[k].tolist() for k in ("h", "a", "b", "connected", "unconnected")},
        },
        "core": core_sites,
        "clean_days": clean_days,
        "storm_hmm": storm_hmm,
        "variables": variables,
        "held_out": held_report,
        # Wet and dry are reported, not graded: rain steps are where the budget is hardest to keep
        "passed": all(held_report[n]["passed"] for n in (*cpm.RULES, "any_test")),
        "skipped": skipped,
    }
    out = Path(args.out) if args.out else paths.model_dir("crimson_parker")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "crimson_parker_calibration.json"
    path.write_text(json.dumps(calibration, indent=1, sort_keys=True))

    print(f"calibrated in {time.time() - began:.0f} s, {len(skipped)} sensors skipped")
    for key, why in skipped.items():
        print(f"  skipped {key}: {why}")
    for name, entry in held_report.items():
        shown = (
            "none judged"
            if entry["rate"] is None
            else (
                f"{entry['rate']:.2e} ({entry['alarms']} alarms, {entry['per_sensor_week']:.3f} a sensor-week)"
            )
        )
        print(f"  held out {name:<14} {shown} against {entry['allowed']:.2e}")
    print(f"wrote {path}")
    return 0 if calibration["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
