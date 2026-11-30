"""Read-only: which way the early-season weight on raw two-point makes points, and what it does to players (the lead's
follow-up of 2026-11-30).  From saved sums only.

1. The control columns a_raw and c_raw (two-point makes less the league's rate, per attempt and per 100), their weight
   fitted on the other seasons' date folds with today's line held as fitted (early_weight.py's method), in points of
   rating per possession-weighted standard deviation of the column in the rated season's date fold; beside it the
   weight they get on the three-quarter folds, and today's line's own weights on twos_made_per100 and
   twos_missed_per100 in the same unit (their spread in the rated season's first three-quarter fold).
2. The 2026 quarter fold's players it moves most, before team totals are held.
4. The line's own shooting inputs, each one's weight alone refitted on the date folds with the rest held: early weight
   against the three-quarter weight, and the test's change.  The sums hold no shuffled copy of the line's own inputs.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/follow_up.py
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
CUTS = ("10", "25", "50")
cfg = load_config()
D = resolve(cfg, "outputs") / "direct" / "looks"
meta = json.loads((D / "names.json").read_text())
at_of = {n: i for i, n in enumerate(meta["names"])}
base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
base_at = np.array([at_of[c] for c in base])


def load(directory):
    out = {}
    for season in SEASONS:
        with np.load(directory / f"season_{season}.npz") as data:
            out[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
    return out


def total(sums, rated):
    parts = [sums[s].scaled(second_prior.season_weight(s, rated, 8.0)) for s in SEASONS if abs(s - rated) > 1]
    return sum(parts[1:], parts[0])


def solve_free(train, fixed_at, w_fixed, free_at):
    Q, c = train.Q, train.c
    gram = Q[np.ix_(free_at, free_at)]
    right = c[free_at] - Q[np.ix_(free_at, fixed_at)] @ w_fixed
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
    g = gram * np.outer(scale, scale)
    return np.linalg.solve(g + 1e-4 * np.mean(np.diag(g)) * np.eye(len(free_at)), right * scale) * scale


def error(s, at, w):
    return (s.yy - 2.0 * w @ s.c[at] + w @ s.Q[np.ix_(at, at)] @ w) / s.sw


def spread(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    return float(np.sqrt(np.average((values - np.average(values, weights=weights)) ** 2, weights=weights)))


random = load(D / "sums")
dates = {cut: load(D / f"sums_looks_cut{cut}") for cut in CUTS}
train_random = {y: total(random, y) for y in SEASONS}
line_w = {y: rating_line._solve(train_random[y], base_at, 1e-4) for y in SEASONS}

# the spread of the line's twos inputs (standardized box rates) in each season's first three-quarter fold
line_inputs = {}
for y in SEASONS:
    x = pd.read_parquet(resolve(cfg, "outputs") / "second_prior" / "rd143_line" / f"inputs_{y}.parquet")
    x = x[(x.side == "O") & (x.repeat == 0) & (x.fold == 0)]
    c = pd.read_parquet(D / "cands" / "rebuilt_base" / f"cands_{y}.parquet")
    poss = c[(c.repeat == 0) & (c.fold == 0)].set_index("player_id").poss
    line_inputs[y] = x.assign(poss=x.player_id.map(poss).fillna(0.0))

# ---------------------------------------------------------------- 1. the control's weight
rows = []
for name in ("a_raw", "c_raw"):
    at = np.array([at_of[f"O:{name}"]])
    for cut in ("random", *CUTS):
        for y in SEASONS:
            cands = pd.read_parquet(D / "cands" / ("rebuilt_base" if cut == "random" else f"looks_cut{cut}")
                                    / f"cands_{y}.parquet")
            fold = cands[(cands.repeat == 0) & (cands.fold == 0)]
            sd = spread(fold[name], fold.poss)
            if cut == "random":
                w = rating_line._solve(train_random[y], np.concatenate([base_at, at]), 1e-4)[-1]
            else:
                w = solve_free(total(dates[cut], y), base_at, line_w[y], at)[0]
            rows.append(dict(column=name, folds=cut, season=y, points_per_sd=w * sd))
weights = pd.DataFrame(rows)
for name in ("twos_made_per100", "twos_missed_per100"):
    i = base.index(f"O:{name}")
    for y in SEASONS:
        x = line_inputs[y]
        weights.loc[len(weights)] = dict(column=f"line: {name}", folds="random", season=y,
                                         points_per_sd=line_w[y][i] * spread(x[name], x.poss))
weights["era"] = pd.cut(weights.season, [1996, 2006, 2016, 2026], labels=[e for e, _, _ in ERAS])
summary = (weights.groupby(["column", "folds"])
           .apply(lambda g: pd.Series({"2026": g[g.season == 2026].points_per_sd.iloc[0],
                                       "min": g.points_per_sd.min(), "max": g.points_per_sd.max(),
                                       "seasons above 0": int((g.points_per_sd > 0).sum()),
                                       **{e: g[g.era == e].points_per_sd.mean() for e, _, _ in ERAS}}),
                  include_groups=False))
print("1. Weight in points of offensive rating per possession-weighted standard deviation of the column")
print(summary.round(3).to_string())
weights.to_csv(D / "follow_up_weights.csv", index=False)

# ---------------------------------------------------------------- 2. movers, 2026's first-quarter fold
names = pd.read_csv(str(D).replace("\\", "/").split("outputs/")[0] + "params/player_names.csv")
names = names.set_index("player_id").player_name
fold = pd.read_parquet(D / "cands" / "looks_cut25" / "cands_2026.parquet")
w = solve_free(total(dates["25"], 2026), base_at, line_w[2026], np.array([at_of["O:c_raw"]]))[0]
fold = fold.assign(name=fold.player_id.map(names), move=w * fold.c_raw)
show = fold[fold.poss >= 300].sort_values("move")[["name", "poss", "att", "c_raw", "move"]]
print(f"\n2. 2026, first quarter, raw two-point makes per 100 at weight {w:+.4f}: the movers with 300 or more "
      "offensive possessions, points per 100 before team totals are held")
print("most lowered\n" + show.head(10).round(3).to_string(index=False))
print("most raised\n" + show.tail(10).iloc[::-1].round(3).to_string(index=False))

# ---------------------------------------------------------------- 4. the line's own shooting inputs refitted early
rows = []
for name in ("twos_made_per100", "twos_missed_per100", "threes_made_per100", "threes_missed_per100",
             "free_throws_made_per100", "free_throws_missed_per100"):
    i = base.index(f"O:{name}")
    keep = np.array([j for j in range(len(base)) if j != i])
    change, early, late = [], [], []
    for y in SEASONS:
        x = line_inputs[y]
        sd = spread(x[name], x.poss)
        w_free = solve_free(total(dates["25"], y), base_at[keep], line_w[y][keep], np.array([base_at[i]]))[0]
        w_new = line_w[y].copy()
        w_new[i] = w_free
        s = dates["25"][y]
        change.append(error(s, base_at, w_new) - error(s, base_at, line_w[y]))
        early.append(w_free * sd)
        late.append(line_w[y][i] * sd)
    change = np.array(change)
    row = dict(input=name, weight_three_quarters_2026=late[-1], weight_first_quarter_2026=early[-1],
               early_over_late_median=float(np.median(np.array(early) / np.array(late))),
               change=change.mean(), z=change.mean() / (change.std(ddof=1) / np.sqrt(30)),
               better=int((change < 0).sum()))
    for e, first, last in ERAS:
        row[e] = change[(np.array(SEASONS) >= first) & (np.array(SEASONS) <= last)].mean()
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(D / "follow_up_line_inputs.csv", index=False)
print("\n4. The line's own offensive shooting inputs, each weight alone refitted on the other seasons' first-quarter "
      "folds, the rest held; weights in points per standard deviation; no shuffled copy exists in the sums")
print(table.round(3).to_string(index=False))
