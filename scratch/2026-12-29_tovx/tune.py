"""The trees' second chance (study.py): gentler trees with a line in each leaf, and trees fitted on what the straight
line leaves.  Same held-out scoring.

    .venv/Scripts/python scratch/2026-12-29_tovx/tune.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from study import GROUPS, OFFENSE, TARGET, _season_centred, boosted, crossfit, line, weighted_r2, year_over_year


def line_then(params):
    def fit(x, y, w):
        first = line(x, y, w)
        rest = boosted(params)(x, y - first(x), w)
        return lambda new: first(new) + rest(new)
    return fit


LEAF_LINE = dict(num_leaves=4, min_child_samples=500, linear_tree=True)
ARMS = {
    "line": line,
    "leaf lines, 100 trees, lambda 10": boosted(dict(n_estimators=100, learning_rate=0.05, linear_lambda=10.0, **LEAF_LINE)),
    "leaf lines, 100 trees, lambda 100": boosted(dict(n_estimators=100, learning_rate=0.05, linear_lambda=100.0, **LEAF_LINE)),
    "leaf lines, 300 trees at 0.02, 3 leaves": boosted(dict(n_estimators=300, learning_rate=0.02, linear_lambda=30.0,
                                                          **{**LEAF_LINE, "num_leaves": 3})),
    "line then 50 trees": line_then(dict(n_estimators=50, learning_rate=0.05, num_leaves=7, min_child_samples=300, reg_lambda=10)),
    "line then 150 trees": line_then(dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=300, reg_lambda=10)),
    "line then 400 trees": line_then(dict(n_estimators=400, learning_rate=0.03, num_leaves=5, min_child_samples=300, reg_lambda=10)),
}


def main():
    panel = pd.read_parquet("outputs/season_panel.parquet")
    rows = panel[(panel.side == "O") & (panel.possessions > 0) & (panel.season.astype(int) <= 2026)].reset_index(drop=True)
    w, years = rows.possessions.to_numpy(float), rows.season.to_numpy(int)
    group = rows.player_id.to_numpy(np.int64) % GROUPS
    y = _season_centred(rows[[TARGET]].astype(float), years, w)[TARGET].to_numpy()
    x = _season_centred(rows[OFFENSE].astype(float), years, w).to_numpy()
    kept, base = {}, None
    for name, fit in ARMS.items():
        started = time.time()
        e = crossfit(x, y, w, years, group, fit)
        kept[name] = e
        base = e if base is None else base
        # the squared miss against the line's, season by season: the mean gap over its standard error
        gaps = np.array([(w[m] * ((y - e)[m] ** 2 - (y - base)[m] ** 2)).sum() / w[m].sum()
                         for m in (years == s for s in np.unique(years))])
        z = 0.0 if name == "line" else gaps.mean() / (gaps.std(ddof=1) / np.sqrt(len(gaps)))
        print(f"{name:42s} r2 {weighted_r2(y, e, w):.4f}  z vs line {z:+.1f}  seasons better {(gaps < 0).sum():2d}/30  "
              f"yoy {year_over_year(rows, y - e)[0]:.3f}  {time.time() - started:.0f}s", flush=True)
    rows[["player_id", "season", "possessions"]].assign(turnovers=y, **kept).to_parquet("outputs/tovx/tune.parquet")


if __name__ == "__main__":
    main()
