"""Experiment 155's read (notes/DECISIONS.md): what holding the pairs' part of Box Adj smaller costs on the within-season
test, from poly152_line's saved sums.  Read-only; writes outputs/csv/share155.csv.

A rated season's weights are solved once, as shipped; its error is then read with the pairs' weights times each share.

    .venv/Scripts/python scratch/2026-12-28_pairs_share/read155.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("scratch/2026-12-26_quiet_pairs").resolve()))
import start  # noqa: E402

from openrapm import rating_line, second_prior as sp  # noqa: E402

SHARES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0]        # 0: the line as solved beside the pairs, the pairs left out
ERAS = {"1997-2006": (1997, 2006), "2007-2016": (2007, 2016), "2017-2026": (2017, 2026), "all 30": (1997, 2026)}

began = time.time()
sums, rows = start.read(), []
for rated in start.SEASONS:
    out = sp.missing_columns(sums, rated, start.SET)
    weights = rating_line.every_weight([start.training(sums, rated)], start.PENALTY, out, start.HEAVY)
    pairs = np.zeros_like(weights)
    pairs[start.HEAVY.columns] = weights[start.HEAVY.columns]
    rest = weights - pairs
    own = sums[rated]
    row = {"season": rated, **{f"{share:g}": own.error(rest + share * pairs) for share in SHARES}}
    # the error is a parabola in the share; its lowest point, seen after the fact, is where the held-back games put it
    curve, slope = pairs @ own.Q @ pairs / own.sw, 2.0 * (rest @ own.Q @ pairs - pairs @ own.c) / own.sw
    rows.append({**row, "lowest_at": -slope / (2.0 * curve), "curve": curve})
    print(f"{rated}: " + ", ".join(f"{share:g} {row[f'{share:g}'] - row['1']:+.4f}" for share in SHARES[1:])
          + f"; lowest at {rows[-1]['lowest_at']:.2f}  ({time.time() - began:.0f}s)", flush=True)
table = pd.DataFrame(rows)
table.to_csv("outputs/csv/share155.csv", index=False)

out = []
for share in SHARES[1:]:
    diff = table.set_index("season")[f"{share:g}"] - table.set_index("season")["1"]
    line = {"share": share}
    for era, (first, last) in ERAS.items():
        line[era] = diff.loc[first:last].mean()
    line["standard error"] = diff.std(ddof=1) / np.sqrt(len(diff))
    line["seasons better"] = int((diff < 0).sum())
    out.append(line)
print("\ncost of each share against 1.0, before the shrink, below 0 is better")
print(pd.DataFrame(out).round(4).to_string(index=False))
print("lowest point of the pooled parabola:", {
    era: round(float((table.lowest_at * table.curve)[table.season.between(*span)].sum()
                     / table.curve[table.season.between(*span)].sum()), 3) for era, span in ERAS.items()})
