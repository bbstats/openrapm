"""Do the tracking dashboards (2014 on) say more about turnovers than the play-by-play does?  Seasons 2014-2026 alone,
trained and scored on those, the same held-out players."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from study import GROUPS, OFFENSE, TARGET, TRACKING, _season_centred, crossfit, weighted_r2, year_over_year
from tune import ARMS

panel = pd.read_parquet("outputs/season_panel.parquet")
rows = panel[(panel.side == "O") & (panel.possessions > 0) & panel.season.astype(int).between(2014, 2026)]
rows = rows[rows[TRACKING].notna().all(axis=1)].reset_index(drop=True)
w, years = rows.possessions.to_numpy(float), rows.season.to_numpy(int)
group = rows.player_id.to_numpy(np.int64) % GROUPS
y = _season_centred(rows[[TARGET]].astype(float), years, w)[TARGET].to_numpy()
for name, columns in (("play-by-play", OFFENSE), ("play-by-play and tracking", OFFENSE + TRACKING)):
    x = _season_centred(rows[columns].astype(float), years, w).to_numpy()
    e = crossfit(x, y, w, years, group, ARMS["line then 50 trees"])
    print(f"{name:28s} rows {len(rows)}  r2 {weighted_r2(y, e, w):.4f}  yoy {year_over_year(rows, y - e)[0]:.3f}")
