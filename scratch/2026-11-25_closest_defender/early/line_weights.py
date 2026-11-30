"""Read-only: today's line for every rated season, as the tests rate it: solved on the random three-quarter tests of
the seasons more than one away, faded at half-life 8, penalty 0.0001 (outputs/direct/looks/sums, whose today's columns
give back `rd143_line`'s sums), and for 2027 as the product rates it, every finished season.  Written to
outputs/direct/early/line_weights.json, {season: {"O:input": weight, ...}}, for early_sums.py --third, whose group
columns are each input times the weight its season's line gives it.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/line_weights.py
"""
import json
import sys

import numpy as np

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

SEASONS = list(range(1997, 2027))
OUT = resolve(load_config(), "outputs")
looks = OUT / "direct" / "looks"
meta = json.loads((looks / "names.json").read_text())
at = {n: i for i, n in enumerate(meta["names"])}
base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
idx = np.array([at[n] for n in base])
sums = {}
for y in SEASONS:
    with np.load(looks / "sums" / f"season_{y}.npz") as data:
        sums[y] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
out = {}
for rated, exclude in [*[(y, 1) for y in SEASONS], (2027, 0)]:
    parts = [sums[y].scaled(second_prior.season_weight(y, rated, 8.0)) for y in SEASONS if abs(y - rated) > exclude]
    w = rating_line._solve(sum(parts[1:], parts[0]), idx, 1e-4)
    out[str(rated)] = {n: float(v) for n, v in zip(base, w)}
(OUT / "direct" / "early" / "line_weights.json").write_text(json.dumps(out, indent=0))
print(f"2027: O:box_prior {out['2027']['O:box_prior']:+.4f}, O:twos_made_per100 {out['2027']['O:twos_made_per100']:+.4f}")
sys.exit(0)
