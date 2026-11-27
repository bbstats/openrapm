"""The 2025-26 path before its counts exist.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/test_2026.py

1. The 2025-26 shot table builds (no truth columns) and the defender inputs build from 2025-26's box scores.
2. A synthetic "no range" and "no defender": 2014-15's 23 complete dates with 1.5% of the served range counts and
   1.5% of the served defender counts removed at random, as in 2024-25 on.  The solve must put about 1.5% of shots
   in "no range" and "no defender", and keep its accuracy on the rest.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import BANDS, CATS, Groups, shots  # noqa: E402
from bands import em_model  # noqa: E402
import defender as dfn  # noqa: E402
from season_run import season_set  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
s26 = shots(2026)
print(f"2025-26: {len(s26)} attempts, {s26.date.nunique()} dates, {s26.game_id.nunique()} games, spot missing "
      f"{(s26.spot_i < 0).sum()}, valid {s26.valid.mean():.4f}, margin range {s26.margin.min()}..{s26.margin.max()}")
X = dfn.long_frame(s26.head(2000), 2026)
print(f"defender inputs for 2025-26: {X.shape}, missing {np.isnan(X).mean():.4f}; bio positions "
      f"{dfn.bio(2026).pos.value_counts().to_dict()}")

day, sv, de, dates, _ = season_set(2015)
rng = np.random.default_rng(4)
sv2 = sv.copy()
tot = sv2[BANDS].to_numpy().copy()
drop = int(0.015 * tot.sum())
cells = np.repeat(np.arange(tot.size), tot.ravel().astype(int))
for c in rng.choice(cells, drop, replace=False):
    tot.flat[c] -= 1
sv2[BANDS] = tot
G = Groups(day, sv2)
print(f"range counts removed {drop}; no-range share of exact counts "
      f"{sum(c[4] for _, c, e in G.items if e) / G.n_exact:.4f}")
h = em_model(day, G, iters=4, init="forced")
P, Q, _ = h[-1]
lg = day.in_log.to_numpy()
truth = day.band.to_numpy()
G0 = Groups(day, sv)
Q0 = em_model(day, G0, iters=4, init="forced")[-1][1]
print(f"mean chance of no range: prior {P[:, 4].mean():.4f}, placed {Q[:, 4].mean():.4f}; range right on logged "
      f"shots (argmax of the four) with counts removed {(Q[lg, :4].argmax(1) == truth[lg]).mean():.4f}, with all "
      f"counts {(Q0[lg, :4].argmax(1) == truth[lg]).mean():.4f}")

de2 = de.copy()
ov = de2.overall.to_numpy()
cells = np.repeat(np.arange(len(ov)), ov.astype(int))
drop = int(0.015 * ov.sum())
hit = np.bincount(rng.choice(cells, drop, replace=False), minlength=len(ov))
# a removed attempt leaves Overall and the one category it belonged to: take it from threes or twos in proportion
three_share = np.where(ov > 0, de2.three / np.maximum(ov, 1), 0)
from_three = np.minimum(np.round(hit * three_share), de2.three)
de2["overall"] = ov - hit
de2["three"] = de2.three - from_three
de2["two"] = de2.overall - de2.three
for c in ["lt6", "lt10", "gt15"]:
    de2[c] = np.minimum(de2[c], de2.two + (de2.three if c == "gt15" else 0))
bst = __import__("lightgbm").Booster(model_file=str(HERE / "cache" / "defender_prior_2014.txt"))
mem_models = dfn.fit_membership(shots(2014))
on = dfn.trainable(day)
slot = np.argmax(day[dfn.D].to_numpy() == day.def_id.to_numpy()[:, None], axis=1)
for label, table in [("all counts", de), ("1.5% of defender counts removed", de2)]:
    X0 = dfn.prior(bst, day, 2015)
    X6 = dfn.fit_counts(day, X0, dfn.membership(mem_models, day), table)
    X5 = dfn.five(X6)
    print(f"{label}: mean chance of no defender {X6[:, 5].mean():.4f}; defender right "
          f"{(X5[on].argmax(1) == slot[on]).mean():.4f}")
