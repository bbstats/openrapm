import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from study import GROUPS, OFFENSE, TARGET, TRACKING, _season_centred, crossfit, weighted_r2
from tune import ARMS
from openrapm.data.panel import _ridge_line
panel = pd.read_parquet("outputs/season_panel.parquet")
rows = panel[(panel.side == "O") & (panel.possessions > 0) & panel.season.astype(int).between(2014, 2026)]
rows = rows[rows[TRACKING].notna().all(axis=1)].reset_index(drop=True)
w, years = rows.possessions.to_numpy(float), rows.season.to_numpy(int)
group = rows.player_id.to_numpy(np.int64) % GROUPS
y = _season_centred(rows[[TARGET]].astype(float), years, w)[TARGET].to_numpy()
early, late = years <= 2024, years >= 2025
PAIR = ["touches_vs_league_avg", "passes_made_vs_league_avg"]
rest = [c for c in TRACKING if c not in PAIR]
for name, cols in (("play-by-play", OFFENSE), ("+ touches and passes", OFFENSE + PAIR), ("+ the other six", OFFENSE + rest), ("+ all eight", OFFENSE + TRACKING)):
    x = _season_centred(rows[cols].astype(float), years, w).to_numpy()
    e = crossfit(x, y, w, years, group, ARMS["line then 50 trees"])
    print(f"{name:22s} 2014-2024 {weighted_r2(y[early], e[early], w[early]):.3f}   2025-2026 {weighted_r2(y[late], e[late], w[late]):.3f}")
x = _season_centred(rows[OFFENSE + PAIR].astype(float), years, w).to_numpy()
for name, m in (("2014-2024", early), ("2025-2026", late)):
    print(name, "line's weights, turnovers per 100 for touches +10% and passes +10%:", (_ridge_line(x[m], y[m, None], w[m])[-2:, 0] / 10).round(2))
