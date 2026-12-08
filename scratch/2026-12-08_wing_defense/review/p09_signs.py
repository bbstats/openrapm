"""Review probe 9: sign checks on the held-back stints (two seasons): the rating sums against the points, and the
defending five's summed height against the points with no rating in the fit."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lean
from openrapm.commands.console import one_thread
THREE = ("steals_per100", "blocks_per100", "height_in")
with one_thread():
    for season in (2004, 2023):
        data = lean.load_season(season, THREE)
        xs, ys, ws = [], [], []
        for f in data.folds:
            g = f.stints
            z = lean.standardize(f.players[list(THREE)].to_numpy(float), f.poss)
            cols = np.column_stack([g.rating_sum_off.to_numpy(float), g.rating_sum_def.to_numpy(float),
                                    lean.lineup_sum(z, f.where["d"]), lean.lineup_sum(z, f.where["o"])])
            xs.append(f.project(cols)); ys.append(f.project(g.y.to_numpy(float)[:, None])[:, 0]); ws.append(f.w)
        x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(ws)
        def fit(columns):
            a = x[:, columns] * np.sqrt(w)[:, None]
            return np.linalg.lstsq(a, y * np.sqrt(w), rcond=None)[0]
        print(season, "points on the two rating sums (1 and 1 if defense is points allowed):", fit([0, 1]).round(3))
        print(season, "points on the defending five's summed z, no rating (steals, blocks, height):", fit([2, 3, 4, 5, 6, 7])[:3].round(3))
        r = data.folds[0].stints
        print(season, "correlation of margin with the home margin signed for the offense:",
              round(np.corrcoef(r.margin, r.margin_h * (2 * r.is_home_off - 1))[0, 1], 4))
