import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from study import GROUPS, OFFENSE, TARGET, TRACKING, _season_centred, crossfit, weighted_r2
from tune import ARMS
panel = pd.read_parquet("outputs/season_panel.parquet")
rows = panel[(panel.side == "O") & (panel.possessions > 0) & panel.season.astype(int).between(2014, 2026)]
rows = rows[rows[TRACKING].notna().all(axis=1)].reset_index(drop=True)
w, years = rows.possessions.to_numpy(float), rows.season.to_numpy(int)
group = rows.player_id.to_numpy(np.int64) % GROUPS
y = _season_centred(rows[[TARGET]].astype(float), years, w)[TARGET].to_numpy()
print(rows[TRACKING].describe(percentiles=[.01, .99]).T[["mean", "std", "min", "1%", "99%", "max"]].round(2).to_string())
print(rows.groupby(years)[TRACKING].std().round(2).to_string())
def go(cols, fit="line then 50 trees"):
    x = _season_centred(rows[cols].astype(float), years, w).to_numpy()
    return crossfit(x, y, w, years, group, ARMS[fit])
b, e = go(OFFENSE), go(OFFENSE + TRACKING)
print(pd.DataFrame({"season": np.unique(years), "pbp": [weighted_r2(y[years == s], b[years == s], w[years == s]) for s in np.unique(years)],
                    "with tracking": [weighted_r2(y[years == s], e[years == s], w[years == s]) for s in np.unique(years)]}).round(3).to_string(index=False))
for c in TRACKING:
    print(f"  + {c:34s} {weighted_r2(y, go(OFFENSE + [c]), w):.4f}   line alone {weighted_r2(y, go(OFFENSE + [c], 'line'), w):.4f}")
