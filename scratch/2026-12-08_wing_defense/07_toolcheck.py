"""The check that lean.py is right: steals, blocks and off-court plus-minus through it must give the Bias page's
held-back numbers (outputs/bias_heldback15/seasons.csv), season by season, in both width runs.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/07_toolcheck.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

use_utf8()
BOX = ("steals_per100", "blocks_per100")
COURT = ("off_court_scored_per100", "off_court_allowed_per100")
TRAITS = (*BOX, "off_court_plus_minus_per100")
theirs = pd.read_csv(wd.ROOT / "outputs/bias_heldback15/seasons.csv")
theirs = theirs[theirs.stat.isin(TRAITS) & theirs.run.isin(lean.RUNS) & theirs.end.isin(["offense", "defense"])]
rows, started = [], time.time()
with one_thread():
    for season in range(1997, 2027):
        data = lean.load_season(season, (*BOX, *COURT))

        def columns(k, fold):
            raw = fold.players.assign(off_court_plus_minus_per100=fold.players.off_court_scored_per100
                                      - fold.players.off_court_allowed_per100)
            z = lean.standardize(raw[list(TRAITS)].to_numpy(float), fold.poss)
            out = {}
            for end, p in lean.ENDS:
                sums = lean.lineup_sum(z, fold.where[p])
                out.update({f"{t}|{end}": sums[:, j] for j, t in enumerate(TRAITS)})
            return out

        fits = data.fit(columns, {t: [f"{t}|offense", f"{t}|defense"] for t in TRAITS})
        for (stage, run, trait, column), value in fits.items():
            end = column.split("|")[1]
            # the page's sign, OpenRAPM minus the games: minus the offense coefficient, the defense coefficient
            rows.append(dict(season=season, run=run, end=end, stat=trait, mine=-value if end == "offense" else value))
        print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
mine = pd.DataFrame(rows)
both = mine.merge(theirs, on=["season", "run", "end", "stat"], how="outer", indicator=True)
print(both._merge.value_counts().to_string())
both["difference"] = (both.mine - both.value).abs()
print("largest difference by stat and run:")
print(both.groupby(["stat", "run"]).difference.max().to_string())
print(both[both.season == 2026].round(5).to_string(index=False))
