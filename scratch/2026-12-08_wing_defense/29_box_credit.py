"""What a steal, a block, a foul and a defensive rebound are worth in the published defensive rating, as a plain line:
the rating (and its prior) of the perimeter regulars of 2018-2026 on their box rates per 100, season levels out.

A description to put a size on read 5: if guarding the other team's top creator costs a defender x steals per 100, how
many rating points is that.  The prior is a boosted model plus a line, so this is its average slope, not its formula.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/29_box_credit.py
"""
import numpy as np
import pandas as pd

import wd

STATS = ["steals_per100", "blocks_per100", "fouls_per100", "def_rebounds_per100"]


def main() -> int:
    regulars = pd.read_parquet(wd.OUT / "regulars.parquet")
    regulars = regulars[(regulars.season >= 2018) & regulars.rating_def.notna()]
    for label, part in (("perimeter regulars", regulars[regulars.group != "guards the big"]), ("all regulars", regulars)):
        part = part.dropna(subset=STATS + ["prior_def", "rating_def", "height_in"])
        x = part[STATS + ["height_in"]].to_numpy(float)
        x = x - part.groupby("season")[STATS + ["height_in"]].transform("mean").to_numpy(float)
        rows = {}
        for target in ("prior_def", "rating_def"):
            y = part[target].to_numpy(float) - part.groupby("season")[target].transform("mean").to_numpy(float)
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            rows[target] = dict(zip(STATS + ["height_in"], coef)) | {"r_squared": 1 - ((y - x @ coef) ** 2).sum() / (y ** 2).sum()}
        print(f"\n{label}, {len(part):,} player-seasons: rating points per 100 for one more of the stat per 100")
        print(pd.DataFrame(rows).T.round(3).to_string())
        print("standard deviations:", part[STATS + ["height_in"]].std().round(3).to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
