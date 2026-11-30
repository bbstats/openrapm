"""Read-only: the early-season lead read again on early folds built as the season in progress is rated (notes/DECISIONS.md,
"Early in a season the folds want a player's made twos counted less", registered 2026-11-30 before its result).

Today's line keeps its weights from the random three-quarter folds (outputs/direct/looks/sums); each added column's
weight is fitted on the other seasons' early folds (faded at half-life 8, penalty 0.0001) with the line held, and scored
on the rated season's early fold.  Every reading is given twice: the first early folds (`openrapm folds --cut`, each
fold's prior scales fitted on its own games) and the held ones (`--hold-prior-scale season_ratings_rebuilt_base_step3
--blend-through 0.75 --blend-from 0.25`, as the season in progress is rated).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/held_read.py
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
LINE_SHOOTING = ["twos_made_per100", "twos_missed_per100", "threes_made_per100", "threes_missed_per100",
                 "free_throws_made_per100", "free_throws_missed_per100"]
cfg = load_config()
OUT = resolve(cfg, "outputs")
FIRST, HELD = OUT / "direct" / "looks", OUT / "direct" / "looks_held"


class Sums:
    def __init__(self, directory, names_from):
        names = json.loads((names_from / "names.json").read_text())["names"]
        self.at = {n: i for i, n in enumerate(names)}
        self.s = {}
        for season in SEASONS:
            with np.load(directory / f"season_{season}.npz") as data:
                self.s[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]),
                                                        sw=float(data["sw"]))

    def idx(self, columns):
        return np.array([self.at[c] for c in columns])

    def train(self, rated):
        parts = [self.s[y].scaled(second_prior.season_weight(y, rated, 8.0)) for y in SEASONS if abs(y - rated) > 1]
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


def summary(change):
    change = np.asarray(change)
    seasons = np.array(SEASONS)
    out = {"change": change.mean(), "z": change.mean() / (change.std(ddof=1) / np.sqrt(len(change))),
           "better": int((change < 0).sum())}
    for era, first, last in ERAS:
        out[era] = change[(seasons >= first) & (seasons <= last)].mean()
    return out


random = Sums(FIRST / "sums", FIRST)
meta = json.loads((FIRST / "names.json").read_text())
base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
line_w = {y: rating_line._solve(random.train(y), random.idx(base), 1e-4) for y in SEASONS}
early = {}
for cut in ("10", "25", "50"):
    early[("first", cut)] = Sums(FIRST / f"sums_looks_cut{cut}", FIRST)
    early[("held", cut)] = Sums(HELD / f"sums_looks_cut{cut}_held", HELD)


def spread(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    return float(np.sqrt(np.average((values - np.average(values, weights=weights)) ** 2, weights=weights)))


def added(sums, cut, column, null):
    """(per-season change with the column, with its shuffled copy, the column's weight per standard deviation)."""
    real, shuffled, weight = [], [], []
    for y in SEASONS:
        tr, s = sums.train(y), sums.s[y]
        fixed = sums.idx(base)
        before = error(s, fixed, line_w[y])
        out = []
        for name in (column, null):
            free = sums.idx([name])
            w = solve_free(tr, fixed, line_w[y], free)
            out.append(error(s, np.concatenate([fixed, free]), np.concatenate([line_w[y], w])) - before)
            if name == column:
                c = pd.read_parquet(FIRST / "cands" / f"looks_cut{cut}" / f"cands_{y}.parquet")
                weight.append(w[0] * spread(c[column[2:]], c.poss))
        real.append(out[0])
        shuffled.append(out[1])
    return np.array(real), np.array(shuffled), np.array(weight)


# ---------------------------------------------------------------- the added column of two-point makes
rows = []
for column in ("O:c_raw", "O:a_raw"):
    for cut in ("10", "25", "50"):
        for kind in ("first", "held"):
            real, null, weight = added(early[(kind, cut)], cut, column, column.replace("O:", "O:shuffled_"))
            r, n = summary(real), summary(null)
            seasons = np.array(SEASONS)
            row = dict(column="per 100" if column == "O:c_raw" else "per attempt", share=f"0.{cut}", folds=kind, **r,
                       shuffled=n["change"], shuffled_z=n["z"])
            for era, first, last in ERAS:
                row[f"weight {era}"] = weight[(seasons >= first) & (seasons <= last)].mean()
            row["weight seasons below 0"] = int((weight < 0).sum())
            row["passes"] = (all(r[e] < 0 and r[e] < n[e] for e, _, _ in ERAS) and r["change"] < n["change"]
                             and (all(row[f"weight {e}"] < 0 for e, _, _ in ERAS)
                                  or all(row[f"weight {e}"] > 0 for e, _, _ in ERAS)))
            rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(HELD / "held_added.csv", index=False)
print("The added column of two-point makes less the league's; below 0 is better")
print(table.round(3).to_string(index=False))

# ---------------------------------------------------------------- the line's six shooting inputs refitted at a quarter
rows = []
for kind in ("first", "held"):
    sums = early[(kind, "25")]
    for name in LINE_SHOOTING:
        i = base.index(f"O:{name}")
        keep = [j for j in range(len(base)) if j != i]
        real, null = [], []
        for y in SEASONS:
            tr, s = sums.train(y), sums.s[y]
            fixed_all = sums.idx(base)
            before = error(s, fixed_all, line_w[y])
            fixed = sums.idx([base[j] for j in keep])
            w = solve_free(tr, fixed, line_w[y][keep], sums.idx([f"O:{name}"]))
            w_new = line_w[y].copy()
            w_new[i] = w[0]
            real.append(error(s, fixed_all, w_new) - before)
            if f"O:shuffled_line_{name}" in sums.at:
                free = sums.idx([f"O:shuffled_line_{name}"])
                w = solve_free(tr, fixed_all, line_w[y], free)
                null.append(error(s, np.concatenate([fixed_all, free]), np.concatenate([line_w[y], w])) - before)
        r = summary(real)
        row = dict(folds=kind, input=name, **r)
        if null:
            n = summary(null)
            row.update(shuffled=n["change"], shuffled_z=n["z"])
        rows.append(row)
refits = pd.DataFrame(rows)
refits.to_csv(HELD / "held_refits.csv", index=False)
print("\nThe line's own shooting inputs, each weight alone refitted on the other seasons' first-quarter folds; the "
      "first folds hold no shuffled copy of them")
print(refits.round(3).to_string(index=False))

# ---------------------------------------------------------------- movers, 2026 first quarter, held
names = pd.read_csv(str(OUT).replace("\\", "/").rsplit("outputs", 1)[0] + "params/player_names.csv")
names = names.set_index("player_id").player_name
sums = early[("held", "25")]
w = solve_free(sums.train(2026), sums.idx(base), line_w[2026], sums.idx(["O:c_raw"]))[0]
fold = pd.read_parquet(FIRST / "cands" / "looks_cut25" / "cands_2026.parquet")
fold = fold.assign(name=fold.player_id.map(names), move=w * fold.c_raw)
show = fold[fold.poss >= 300].sort_values("move")[["name", "poss", "att", "c_raw", "move"]]
print(f"\n2026, first quarter, held scales, weight {w:+.4f} a unit: points per 100 before team totals are held")
print("most lowered\n" + show.head(10).round(3).to_string(index=False))
print("most raised\n" + show.tail(10).iloc[::-1].round(3).to_string(index=False))

# ---------------------------------------------------------------- the prior scales themselves
rows = []
for cut in ("10", "25", "50"):
    for y in SEASONS:
        got = {}
        for kind, tag in (("fitted", f"looks_cut{cut}"), ("held", f"looks_cut{cut}_held")):
            p = pd.read_parquet(OUT / "within" / tag / f"players_{y}_r0_f0.parquet",
                                columns=["prior_scale_off", "prior_scale_def"])
            got[kind] = (float(p.prior_scale_off.iloc[0]), float(p.prior_scale_def.iloc[0]))
        rows.append(dict(share=f"0.{cut}", season=y, fitted_off=got["fitted"][0], held_off=got["held"][0],
                         fitted_def=got["fitted"][1], held_def=got["held"][1]))
scales = pd.DataFrame(rows)
scales.to_csv(HELD / "held_scales.csv", index=False)
print("\nThe prior scales: each early fold's own fitted ones against the held ones, mean and spread over 30 seasons")
print(scales.groupby("share")[["fitted_off", "held_off", "fitted_def", "held_def"]].agg(["mean", "std"]).round(2)
      .to_string())
