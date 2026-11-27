"""Season matchup totals 2018-2027 against the league's box-score totals: does the pair table's coverage of attempts,
threes, free throws and blocks change across seasons (a definition change would be a trap)?"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, R, pairs, box  # noqa: E402

pd.set_option("display.width", 250)
rows = []
for s in range(2018, 2028):
    ms = pd.read_parquet(R / f"dashboards/matchups/season/{s}_RS.parquet")
    gl = pd.read_parquet(R / f"gamelog/{s}_RS.parquet")
    dup = ms.duplicated(["OFF_PLAYER_ID", "DEF_PLAYER_ID"]).sum()
    d_over = pd.read_parquet(R / f"dashboards/tracking/defend_overall/{s}_RS.parquet")
    hp = pd.read_parquet(R / f"dashboards/hustle/players/{s}_RS.parquet")
    rows.append(dict(season=s, pair_rows=len(ms), duplicate_pairs=int(dup), box_fga=int(gl.FGA.sum()),
                     pairs_fga_share=ms.MATCHUP_FGA.sum() / gl.FGA.sum(),
                     pairs_fg3a_share=ms.MATCHUP_FG3A.sum() / gl.FG3A.sum(),
                     pairs_fta_share=ms.MATCHUP_FTA.sum() / gl.FTA.sum(),
                     pairs_blk_share=ms.MATCHUP_BLK.sum() / gl.BLK.sum(),
                     pairs_sfl_per_team_game=ms.SFL.sum() / (len(gl.GAME_ID.unique()) * 2),
                     closest_fga_share=d_over.D_FGA.sum() / gl.FGA.sum(),
                     contested_per_fga=hp.CONTESTED_SHOTS.sum() / gl.FGA.sum(),
                     games=gl.GAME_ID.nunique()))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
t.to_csv(OUT / "q1_season_coverage.csv", index=False)
# the per-game 2027 files against the season 2027 file
m = pairs()
print("2027 per-game pair FGA", m.matchupFieldGoalsAttempted.sum(), "box", box().fieldGoalsAttempted.sum())
