"""Step 3 of "Do the looks make shot stats settle faster?": fit every constant on seven seasons, score the eighth.

    OMP_NUM_THREADS=3 .venv/Scripts/python scratch/2026-11-25_closest_defender/stabilize/read.py

Reads out/units_<season>.parquet (units.py).  For one unit, its first n games give A attempts, M makes and E_x expected
makes under price x; L is the league's make rate on that value that season.  Each estimate of the unit's make rate over
the games it is scored on (points per attempt = value x make rate):

    e1  raw, padded             L + (M - A L) / (A + k)
    e2  play-by-play looks      L + w1 (E_loc - A L) / (A + k1)                                + (M - E_loc) / (A + ks)
    e3  range looks             L + w1 (E_loc - A L) / (A + k1) + w2 (E_rng - E_loc) / (A + k2) + (M - E_rng) / (A + ks)
    e4  range, dribble, touch   e3's terms + w3 (E_full - E_rng) / (A + k3), surprise M - E_full
  checks, not in the rule:
    e3_prior     e3 with the range chances' own play-by-play prior in place of the placed chances
    e3_placebo   e3 with chances placed from another date's counts for a shooter with the same attempts
    e4_prior     e4 with the prior chances of all three fields
    e2_vol, e3_vol, e4_vol   + wv x (the unit's attempts per game in its first n, standardized on the training rows)

Each look has a weight w and a padding k, so a look seen over few attempts counts for less; the surprise has its own
padding.  Every w and k is fitted, for each stat, value, target and n, by weighted least squares on the other seven
seasons (weight: attempts in the target) and applied to the season left out.

Writes out/preds.parquet (one row per unit, season, n and target with every estimate) and out/params.csv.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SEASONS = [2014, 2015, 2016, 2017, 2019, 2024, 2025, 2026]
ESTIMATES = {
    "e1": None,
    "e2": ["loc"],
    "e3": ["loc", "rng"],
    "e4": ["loc", "rng", "full"],
    "e3_prior": ["loc", "rng_prior"],
    "e3_placebo": ["loc", "rng_placebo"],
    "e4_prior": ["loc", "rng_prior", "full_prior"],
    "e2_vol": ["loc"],
    "e3_vol": ["loc", "rng"],
    "e4_vol": ["loc", "rng", "full"],
    # added after the first result
    "e4_dtplacebo": ["loc", "rng", "full_dtplacebo"],
    "e1_vol": None,
}
FIXED_ESTIMATES = ["e1", "e2", "e3", "e4", "e1_vol", "e2_vol", "e3_vol", "e4_vol"]


def say(msg):
    print(f"{time.strftime('%I:%M:%S %p')}  {msg}", flush=True)


def predict(name, theta, d):
    A, M, L = d["A"], d["M"], d["L"]
    if name == "e1":
        return L + (M - A * L) / (A + np.exp(theta[0]))
    if name == "e1_vol":
        return L + (M - A * L) / (A + np.exp(theta[0])) + theta[1] * d["z"]
    looks = ESTIMATES[name]
    out = L.copy()
    prev = A * L
    for j, look in enumerate(looks):
        E = d[f"E_{look}"]
        out = out + theta[2 * j] * (E - prev) / (A + np.exp(theta[2 * j + 1]))
        prev = E
    i = 2 * len(looks)
    out = out + (M - prev) / (A + np.exp(theta[i]))
    if name.endswith("_vol"):
        out = out + theta[i + 1] * d["z"]
    return out


def start(name):
    if name in ("e1", "e1_vol"):
        tail = [0.0] if name == "e1_vol" else []
        return [np.array([np.log(300.0)] + tail), np.array([np.log(30.0)] + tail)]
    looks = ESTIMATES[name]
    tail = [0.0] if name.endswith("_vol") else []
    a = np.array([v for _ in looks for v in (1.0, np.log(50.0))] + [np.log(300.0)] + tail)
    b = np.array([v for _ in looks for v in (0.5, np.log(500.0))] + [np.log(3000.0)] + tail)
    return [a, b]


def bounds(name):
    if name in ("e1", "e1_vol"):
        return [(-2.0, 13.0)] + ([(-1.0, 1.0)] if name == "e1_vol" else [])
    looks = ESTIMATES[name]
    b = [x for _ in looks for x in ((-3.0, 3.0), (-2.0, 13.0))] + [(-2.0, 13.0)]
    return b + ([(-1.0, 1.0)] if name.endswith("_vol") else [])


def fit(name, d):
    y, B = d["y"], d["B"]
    best = None
    for x0 in start(name):
        def loss(theta):
            r = predict(name, theta, d) - y
            return float((B * r * r).sum() / B.sum()) * 1e4
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds(name))
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def arrays(t: pd.DataFrame, zmean=None, zsd=None):
    d = {c: t[c].to_numpy(float) for c in t.columns if c in ("A", "M", "L", "B", "Y") or c.startswith("E_")}
    d["y"] = d["Y"] / d["B"]
    apg = t.A.to_numpy(float) / t.n.to_numpy(float)
    if zmean is None:
        zmean, zsd = apg.mean(), apg.std() + 1e-9
    d["z"] = (apg - zmean) / zsd
    return d, zmean, zsd


def main():
    units = pd.concat([pd.read_parquet(OUT / f"units_{s}.parquet") for s in SEASONS], ignore_index=True)
    say(f"{len(units)} rows over {units.season.nunique()} seasons")
    preds, params = [], []
    groups = list(units.groupby(["stat", "value", "mode", "n"]))
    t0 = time.time()
    for gi, ((stat, value, mode, n), t) in enumerate(groups):
        names = list(ESTIMATES) if mode == "rest" else FIXED_ESTIMATES
        for held in SEASONS:
            train, test = t[t.season != held], t[t.season == held]
            if test.empty:
                continue
            dtr, zm, zs = arrays(train)
            dte, _, _ = arrays(test, zm, zs)
            row = test[["season", "stat", "value", "mode", "n", "unit", "cluster", "A", "B", "Y", "V", "L"]].copy()
            for name in names:
                theta = fit(name, dtr)
                row[name] = predict(name, theta, dte)
                params.append(dict(stat=stat, value=value, mode=mode, n=n, held_out=held, estimate=name,
                                   theta=" ".join(f"{v:.4f}" for v in theta),
                                   median_A=float(np.median(dtr["A"]))))
            preds.append(row)
        if gi % 10 == 9:
            say(f"  {gi + 1} of {len(groups)} groups [{time.time() - t0:.0f}s]")
    pd.concat(preds, ignore_index=True).to_parquet(OUT / "preds.parquet", index=False)
    pd.DataFrame(params).to_csv(OUT / "params.csv", index=False)
    say("written out/preds.parquet and out/params.csv")


if __name__ == "__main__":
    main()
