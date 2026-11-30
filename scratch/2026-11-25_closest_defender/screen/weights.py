"""Read-only: the weight a candidate gets beside today's line, in points of rating per standard deviation of the
candidate, and the players it moves most in one fold of a season (describe an input from its built weight, never from
intuition).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/weights.py D:c_clock 2026
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
column, rated = sys.argv[1], int(sys.argv[2])
cfg = load_config()
directory = resolve(cfg, "outputs") / "direct" / "looks"
meta = json.loads((directory / "names.json").read_text())
at_of = {name: i for i, name in enumerate(meta["names"])}
base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
sums = {}
for season in range(1997, 2027):
    with np.load(directory / "sums" / f"season_{season}.npz") as data:
        sums[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
parts = [sums[s].scaled(second_prior.season_weight(s, rated, 8.0)) for s in sums if abs(s - rated) > 1]
train = sum(parts[1:], parts[0])
at = np.array([at_of[c] for c in [*base, column]])
weights = rating_line._solve(train, at, 1e-4)
weight = weights[-1]
name = column[2:]
cands = pd.read_parquet(directory / "cands" / "rebuilt_base" / f"cands_{rated}.parquet")
fold = cands[(cands.repeat == 0) & (cands.fold == 0)].copy()
spread = np.sqrt(np.average(fold[name] ** 2, weights=fold.poss))
print(f"{column} for {rated}: weight {weight:+.4f} a unit; one possession-weighted standard deviation of it, "
      f"{spread:.4f}, moves a prior by {weight * spread:+.3f} points per 100 before the team totals are held")
names = pd.read_csv(__file__.replace("\\", "/").split("scratch/")[0] + "params/player_names.csv")
names = names.set_index(names.columns[0])[names.columns[1]]
fold["name"] = fold.player_id.map(names)
fold["move"] = weight * fold[name]
big = fold[fold.poss >= 1000].sort_values("move")
show = ["name", "poss", "att", name, "move"]
print("most lowered, 1,000 or more possessions in the fit games of fold r0 f0:")
print(big.head(12)[show].round(3).to_string(index=False))
print("most raised:")
print(big.tail(12)[show].round(3).to_string(index=False))
