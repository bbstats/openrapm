"""Read-only: the candidates' weights fitted for the season so far.  read.py fits every weight on the random folds,
three quarters of a season, and scores the date folds with them; there a column the line already reads in other forms
gets whatever weight is left, which may not be what a quarter of a season wants.  Here today's line keeps its weights
from the random folds and only the added columns' weights are fitted (with "beside raw makes", raw makes is fitted the
same way in both arms, so the row is what the looks add to raw makes re-weighted for the season so far), on the other seasons' date folds (the seasons
more than one away, faded at half-life 8, the same penalty), then scored on the rated season's date folds.  A line
fitted whole on one date fold a season is unstable (read.py --train-on-date: today's line alone reads 51,830 against
3,660), which is why the line itself stays as fitted.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/early_weight.py
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
SEASONS = list(range(1997, 2027))
B_SEASONS = list(range(2014, 2027))
ERAS_A = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
ERAS_B = (("2014-2016", 2014, 2016), ("2017-2026", 2017, 2026))
CHECKS = [("raw makes per attempt", [], ["a_raw"], False), ("raw makes per 100", [], ["c_raw"], False),
          ("where he shoots from per attempt", [], ["a_loc"], False),
          ("where he shoots from per 100", [], ["c_loc"], False),
          ("the surprise per attempt", [], ["a_surprise"], False), ("the surprise per 100", [], ["c_surprise"], False),
          ("the surprise per attempt beside raw makes", ["a_raw"], ["a_surprise"], False),
          ("the surprise per 100 beside raw makes", ["c_raw"], ["c_surprise"], False),
          ("the three looks per attempt", [], ["a_loc", "a_clock", "a_surprise"], False),
          ("the three looks per attempt beside raw makes", ["a_raw"], ["a_loc", "a_clock", "a_surprise"], False),
          ("the three looks per 100 beside raw makes", ["c_raw"], ["c_loc", "c_clock", "c_surprise"], False),
          ("the fuller surprise per attempt", [], ["b_surprise"], True),
          ("the fuller surprise per attempt beside raw makes", ["a_raw"], ["b_surprise"], True),
          ("dribble and touch step per attempt beside raw makes", ["a_raw"], ["b_dt"], True)]


def load(directory):
    out = {}
    for season in SEASONS:
        with np.load(directory / f"season_{season}.npz") as data:
            out[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
    return out


def total(sums, seasons, rated):
    parts = [sums[s].scaled(second_prior.season_weight(s, rated, 8.0)) for s in seasons if abs(s - rated) > 1]
    return sum(parts[1:], parts[0])


def fixed_then_free(train_random, train_date, score, fixed_at, free_at):
    """Weights on `fixed_at` from the random folds (the line as fitted), on `free_at` solved on the date folds with
    the fixed part held; the rated season's error."""
    w_fixed = rating_line._solve(train_random, fixed_at, 1e-4)
    Q, c = train_date.Q, train_date.c
    gram = Q[np.ix_(free_at, free_at)]
    right = c[free_at] - Q[np.ix_(free_at, fixed_at)] @ w_fixed
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train_date.sw, 1e-14))
    g = gram * np.outer(scale, scale)
    w_free = np.linalg.solve(g + 1e-4 * np.mean(np.diag(g)) * np.eye(len(free_at)), right * scale) * scale
    at = np.concatenate([fixed_at, free_at])
    w = np.concatenate([w_fixed, w_free])
    return (score.yy - 2.0 * w @ score.c[at] + w @ score.Q[np.ix_(at, at)] @ w) / score.sw


def summary(change, seasons, eras):
    seasons = np.asarray(seasons)
    out = {"all": change.mean(), "se": change.std(ddof=1) / np.sqrt(len(change)),
           "z": change.mean() / (change.std(ddof=1) / np.sqrt(len(change))), "better": int((change < 0).sum()),
           "of": len(change)}
    for era, first, last in eras:
        part = change[(seasons >= first) & (seasons <= last)]
        out[era] = part.mean()
    return out


def main():
    cfg = load_config()
    directory = resolve(cfg, "outputs") / "direct" / "looks"
    meta = json.loads((directory / "names.json").read_text())
    at_of = {n: i for i, n in enumerate(meta["names"])}
    base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
    random = load(directory / "sums")
    rows = []
    for cut in ("10", "25", "50"):
        date = load(directory / f"sums_looks_cut{cut}")
        for label, given, added, is_b in CHECKS:
            seasons, eras = (B_SEASONS, ERAS_B) if is_b else (SEASONS, ERAS_A)
            fixed = np.array([at_of[c] for c in base])
            given_at = [at_of[f"O:{n}"] for n in given]
            for kind, names in (("real", added), ("shuffled", [f"shuffled_{n}" for n in added])):
                free = np.array([*given_at, *[at_of[f"O:{n}"] for n in names]])
                change = []
                for rated in seasons:
                    tr = total(random, seasons if is_b else SEASONS, rated)
                    td = total(date, seasons, rated)
                    with_it = fixed_then_free(tr, td, date[rated], fixed, free)
                    if given_at:
                        without = fixed_then_free(tr, td, date[rated], fixed, np.array(given_at))
                    else:
                        w0 = rating_line._solve(tr, fixed, 1e-4)
                        s = date[rated]
                        without = (s.yy - 2.0 * w0 @ s.c[fixed] + w0 @ s.Q[np.ix_(fixed, fixed)] @ w0) / s.sw
                    change.append(with_it - without)
                result = summary(np.array(change), seasons, eras)
                if kind == "real":
                    row = dict(share=f"0.{cut}", check=label, **result)
                else:
                    row.update(shuffled=result["all"], shuffled_z=result["z"])
            row["passes"] = all(row[e] < 0 for e, _, _ in eras) and row["all"] < min(row["shuffled"], 0.0)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(directory / "early_weight.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
