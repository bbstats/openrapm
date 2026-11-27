"""Stage 9b (no requests): per attacker, matchup attempts summed over his defenders against his box-score attempts,
for the one game per season asked in stage 8 (2017-18, 2018-19, 2025-26) and every 2026-27 game of the test date."""
import sys
from pathlib import Path

import pandas as pd

from truth import DATES, box

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RAW = Path("A:/code/spmm/data/raw/dashboards/matchups/games/2027")
import glob

rows = []
for season, f in [(2018, "flat_boxscorematchupsv3_2018.csv"), (2019, "flat_boxscorematchupsv3_2019.csv"),
                  (2026, "flat_boxscorematchupsv3_2026.csv"), (2027, None)]:
    if f:
        m = pd.read_csv(HERE / f)
        from s8_boxscores import GAME
        gid = GAME[season]
        g = pd.read_parquet(f"A:/code/spmm/data/raw/gamelog/{season}_RS.parquet")
        g = g[g.GAME_ID == gid] if gid else g.iloc[0:0]
        att = "personId"
    else:
        games = box(season, DATES[season]).GAME_ID.unique()
        m = pd.concat([pd.read_parquet(RAW / f"{x}.parquet") for x in games if (RAW / f"{x}.parquet").exists()])
        g = box(season, DATES[season])
        att = "personIdOff"
    s = m.groupby(att)[["matchupFieldGoalsAttempted", "matchupFieldGoalsMade"]].sum()
    b = g.set_index("PLAYER_ID")[["FGA", "FGM"]]
    j = s.join(b, how="inner")
    rows.append(dict(season=season, attackers=len(j), matchup_FGA=int(j.matchupFieldGoalsAttempted.sum()),
                     box_FGA=int(j.FGA.sum()), matchup_FGM=int(j.matchupFieldGoalsMade.sum()), box_FGM=int(j.FGM.sum()),
                     attackers_equal=int((j.matchupFieldGoalsAttempted == j.FGA).sum()),
                     attackers_over=int((j.matchupFieldGoalsAttempted > j.FGA).sum())))
print(pd.DataFrame(rows).to_string())
