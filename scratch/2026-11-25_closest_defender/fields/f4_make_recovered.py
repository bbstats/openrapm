"""Question 2, the make model: what the chances recovered from per-quarter counts are worth, field by field.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f4_make_recovered.py [variant]

variant "log" (default): counts built from the log itself (f3_solve.py's cache/solved_*).  variant "noisy": counts
built from a simulated served version of each shot's range (f7_noise.py's cache/noisy_*), the ceiling discounted
for the site's reprocessing.

Same make model as f2b_true_lgb.py: the inputs inside the LightGBM (nested, held out by game), a ridge shooter term
on top.  (a) 2014-15 held out by game; (b) LightGBM fitted on 2013-14, scored on 2014-15.

writes f4_make_<variant>.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from f2_true import cached_base, full_base  # noqa: E402
from fcommon import FIELDS, PBP, clustered_se, heldout_losses, load, shooter_only_losses  # noqa: E402

CACHE = HERE / "cache"
OTHERS = ["dribbles", "touch", "clock", "general"]
RAWCOL = {"range": "def_dist", "dribbles": "dribbles", "touch": "touch_time", "clock": "shot_clock",
          "general": "c_general"}


def add_chances(s, season, variant):
    for f in FIELDS:
        prefix = "solved" if variant == "log" else "noisy"
        Q = np.load(CACHE / f"{prefix}_{season}_{f}.npy")
        for k in range(Q.shape[1]):
            s[f"q_{f}_{k}"] = Q[:, k]
        if season == 2015 and variant == "log":
            Pl = np.load(CACHE / f"placebo_{season}_{f}.npy")
            for k in range(Pl.shape[1]):
                s[f"pl_{f}_{k}"] = Pl[:, k]
    return s


def qcols(f, kind="q"):
    return [f"{kind}_{f}_{k}" for k in range(len(FIELDS[f]))]


def sets(variant):
    R = qcols("range")
    out = {"play-by-play + shooter": [],
           "+ recovered range": R}
    for f in OTHERS:
        out[f"+ recovered range + recovered {f}"] = R + qcols(f)
    out["+ recovered range + all four recovered"] = R + sum((qcols(f) for f in OTHERS), [])
    if variant == "log":
        for f in OTHERS:
            out[f"+ recovered range + true {f}'s range"] = R + [f"c_{f}"]
            out[f"+ recovered range + true {f}"] = R + [RAWCOL[f]]
        out["+ recovered range + all four true"] = R + [RAWCOL[f] for f in OTHERS]
        out["PLACEBO + range from counts moved to another quarter"] = qcols("range", "pl")
        for f in OTHERS:
            out[f"PLACEBO + recovered range + {f} from counts moved to another quarter"] = R + qcols(f, "pl")
        out["+ true distance's range"] = ["c_range"]
        out["+ true distance"] = ["def_dist"]
        out["PLACEBO + recovered range + all four from counts moved to another quarter"] = \
            R + sum((qcols(f, "pl") for f in OTHERS), [])
        out["+ recovered range + all four true ranges"] = R + [f"c_{f}" for f in OTHERS]
        out["PLACEBO + recovered range + dribbles and touch from counts moved to another quarter"] = \
            R + qcols("dribbles", "pl") + qcols("touch", "pl")
    out["+ recovered range + recovered dribbles and touch"] = R + qcols("dribbles") + qcols("touch")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    variant = sys.argv[1] if len(sys.argv) > 1 else "log"
    s14 = add_chances(load(2014), 2014, variant)
    s15 = add_chances(load(2015), 2015, variant)
    games = s15.game_id.to_numpy()
    rows = []
    for design in ("a", "b"):
        L = {}
        for i, (name, feats) in enumerate(sets(variant).items()):
            path = CACHE / f"loss_rec_{variant}_{design}_{i}.npy"
            if path.exists():
                L[name] = np.load(path)
            else:
                if design == "a":
                    b = cached_base(s15, 2015, f"rec_{variant}_{i}", PBP + feats)
                    L[name] = heldout_losses(s15, b, None)
                else:
                    if name.startswith("PLACEBO"):
                        continue
                    z = full_base(s14, s15, PBP + feats, "14to15", f"rec_{variant}_{i}")
                    L[name] = shooter_only_losses(s15, z)
                np.save(path, L[name])
            print(f"({design}) {name}: {L[name].mean():.5f}", flush=True)
        ref, rr = L["play-by-play + shooter"], L["+ recovered range"]
        for name, l in L.items():
            r = dict(design="2014-15 held out by game" if design == "a" else "fitted on 2013-14, scored on 2014-15",
                     inputs=name, log_loss=l.mean(), gain=(ref - l).mean(), gain_se=clustered_se(ref - l, games),
                     gain_over_recovered_range=(rr - l).mean(), gain_over_recovered_range_se=clustered_se(rr - l, games))
            for v in (2, 3):
                m = (s15.value == v).to_numpy()
                r[f"gain_over_recovered_range_{v}s"] = (rr[m] - l[m]).mean()
                r[f"gain_over_recovered_range_{v}s_se"] = clustered_se(rr[m] - l[m], games[m])
            rows.append(r)
    out = pd.DataFrame(rows)
    if variant == "log":
        for d in out.design.unique():
            m = out.design == d
            g = out[m].set_index("inputs").gain_over_recovered_range
            for f in OTHERS:
                true = g.get(f"+ recovered range + true {f}")
                if true is not None:
                    out.loc[m & (out.inputs == f"+ recovered range + recovered {f}"), "share_of_true_gain"] = \
                        g[f"+ recovered range + recovered {f}"] / true
            if "+ recovered range + all four true" in g:
                out.loc[m & (out.inputs == "+ recovered range + all four recovered"), "share_of_true_gain"] = \
                    g["+ recovered range + all four recovered"] / g["+ recovered range + all four true"]
            gg = out[m].set_index("inputs").gain
            out.loc[m & (out.inputs == "+ recovered range"), "share_of_true_gain"] = \
                gg["+ recovered range"] / gg["+ true distance"]
    print(out.round(5).to_string(index=False))
    out.to_csv(HERE / f"f4_make_{variant}.csv", index=False)


if __name__ == "__main__":
    main()
