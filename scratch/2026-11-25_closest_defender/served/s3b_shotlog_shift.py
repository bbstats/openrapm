"""Why the site's bands and the 2014-15 shot log disagree: totals by band, and the best shift of the log's distance
(site band = log distance + delta, binned) for the players whose every shot is in the log.  No requests."""
import sys

import numpy as np
import pandas as pd

from ask import load, table
from truth import BANDS, DATES, box

sys.stdout.reconfigure(encoding="utf-8")
season, date = 2015, DATES[2015]
log = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/shared/shotlog_2015_joined.parquet")
raw = pd.read_parquet("A:/code/spmm/data/tracking/shotlog_openml/dataset_42806.pq")
print("raw shot log columns:", list(raw.columns))
bx = box(season, date)
games = bx["GAME_ID"].unique()
log = log[log.game_id.isin(games)].copy()
site = pd.DataFrame({b: table(load(f"shooter_{season}_band_{b.split(' ')[0]}")).set_index("PLAYER_ID")["FGA"]
                     for b in BANDS}).fillna(0)
bfa = bx.set_index("PLAYER_ID").FGA
full = log.groupby("shooter").size()
complete = full.index[full.values == bfa.reindex(full.index).fillna(-1).values]
sub = log[log.shooter.isin(complete)]
s = site.reindex(complete).fillna(0)
print("players", len(complete), "shots", len(sub))
print("site totals by band:", s.sum().astype(int).to_dict())
for delta in [-1.0, -0.5, -0.3, 0.0, 0.3, 0.5, 1.0]:
    cut = pd.cut(sub.def_dist + delta, [-np.inf, 2, 4, 6, np.inf], right=False, labels=BANDS)
    m = sub.assign(band=cut).groupby(["shooter", "band"], observed=False).size().unstack(fill_value=0).reindex(complete).fillna(0)
    print(f"delta {delta:+.1f}: log totals {m.sum().astype(int).to_dict()}  shots off {int(np.abs(m.values - s.values).sum())}"
          f"  players all-equal {int((m.values == s.values).all(axis=1).sum())}")
# per-game: is the disagreement concentrated in some arenas (SportVU calibration by building)?
cut = pd.cut(sub.def_dist, [-np.inf, 2, 4, 6, np.inf], right=False, labels=BANDS)
m = sub.assign(band=cut).groupby(["shooter", "band"], observed=False).size().unstack(fill_value=0).reindex(complete).fillna(0)
off = pd.Series(np.abs(m.values - s.values).sum(axis=1), index=complete)
g = bx.set_index("PLAYER_ID").GAME_ID.reindex(complete)
print("shots off by game (of shots):")
print(pd.concat([off.groupby(g).sum().rename("off"), sub.groupby("game_id").size().rename("shots")], axis=1).to_string())
