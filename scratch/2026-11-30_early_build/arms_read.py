"""Read-only: every arm of the season-so-far test against every other, from the within-season WOWY test's season
files (outputs/csv/wowy_early_cutNN_seasons.csv, score.sh): the paired difference season by season, its standard
error and z over the 30 seasons, the seasons better, and the mean in each era; on the shipped stage and before step 4.

    python scratch/2026-11-30_early_build/arms_read.py 10 25
"""
import sys

import numpy as np
import pandas as pd

from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
out = resolve(load_config(), "outputs") / "csv"
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
PAIRS = (("on", "off"), ("gap", "off"), ("pair", "off"), ("noise", "off"), ("on", "gap"), ("on", "pair"))
NAMES = {"on": "both fixes", "gap": "missed-games gap alone", "pair": "two-point pair alone", "off": "shipped",
         "noise": "noise control"}
rows = []
for cut in sys.argv[1:]:
    table = pd.read_csv(out / f"wowy_early_cut{cut}_seasons.csv")
    for stage in ("step4", "step3"):
        part = table[(table.stage == stage) & (table.slice == "all")]
        wide = part.pivot(index="season", columns="system", values="error")
        for a, b in PAIRS:
            if a not in wide.columns or b not in wide.columns:
                continue
            diff = (wide[a] - wide[b]).dropna()
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            row = {"share": f"0.{cut}", "stage": "shipped" if stage == "step4" else "before step 4",
                   "arm": NAMES[a], "against": NAMES[b], "change": diff.mean(), "se": se,
                   "z": diff.mean() / se if se > 0 else np.nan, "better": f"{int((diff < 0).sum())} of {len(diff)}"}
            for era, first, last in ERAS:
                row[era] = diff[(diff.index >= first) & (diff.index <= last)].mean()
            rows.append(row)
result = pd.DataFrame(rows)
result.to_csv(out / "wowy_early_arms.csv", index=False)
print(result.round(3).to_string(index=False))
