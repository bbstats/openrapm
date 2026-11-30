"""Read-only, beside ext2_read.py's condition 4: the shuffled-only steps again with no copy shuffled inside a tier.  A
tier column shuffled among its own tier's players keeps the tier, so it still says roughly how much a player has played;
here every candidate's copy is shuffled among all of the season's players: each input's, the gap's, and for each tier
the plain role input shuffled among all players and cut to that tier.  Also the final set with the plain role column
added, the reading of "survive" not taken.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext2_null.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

source = (Path(__file__).parent / "ext2_read.py").read_text(encoding="utf-8").split("final, rows = procedure()")[0]
space: dict = {"__name__": "ext2_functions"}
exec(compile(source, "ext2_read.py", "exec"), space)
f = space
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
PAIR, CANDS, R, changes, summary = f["PAIR"], f["CANDS"], f["R"], f["changes"], f["summary"]
TWO = ("0.10", "0.25")
pool = [c for c in CANDS if c[0] != "tier" and c not in PAIR]
pair_c = changes(R(PAIR), (*TWO, "0.05", "0.15", "0.35"))
chosen, rows = [], []
for step in range(1, 7):
    base = changes(R(PAIR) + [(c, True) for c in chosen], TWO)
    best = None
    for c in pool:
        if c in chosen:
            continue
        r = changes(R(PAIR) + [(x, True) for x in chosen + [c]], TWO)
        gain = (r["0.10"] - base["0.10"]).mean() + (r["0.25"] - base["0.25"]).mean()
        if best is None or gain < best[0]:
            best = (gain, c)
    chosen.append(best[1])
    total = changes(R(PAIR) + [(x, True) for x in chosen], TWO)
    rows.append(dict(step=step, picked=f"shuffled {f['label'](best[1])}",
                     beyond_pair_tenth=(total["0.10"] - pair_c["0.10"]).mean(),
                     beyond_pair_quarter=(total["0.25"] - pair_c["0.25"]).mean()))
    print(rows[-1], flush=True)
print("\nShuffled among all players only, from the pair")
print(pd.DataFrame(rows).round(4).to_string(index=False))

final = PAIR + [f["gapc"]("O"), f["tier"]("D", 3), f["tier"]("D", 4), f["inp"]("O", "turnovers_per100")]
plus = final + [f["inp"]("O", "team_possession_share")]
shares = (*TWO, "0.50", "0.05", "0.15", "0.35")
a, b = changes(R(final), shares), changes(R(plus), shares)
print("\nThe final set with the plain offense role column added, against the final set")
print(pd.DataFrame([dict(share=s, **summary(b[s] - a[s])) for s in shares]).round(4).to_string(index=False))
