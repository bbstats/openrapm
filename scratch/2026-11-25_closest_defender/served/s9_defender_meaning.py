"""Stage 9 (no requests): per defender and game, the closest-defender attempts (leaguedashptdefend, one date = one
game) against hustle's contested shots (on disk, 2016-17 on) and the matchup attempts (boxscorematchupsv3; on disk
for 2026-27, asked in stage 8 for one game in 2017-18, 2018-19, 2025-26)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ask import load, table
from truth import DATES, box

sys.stdout.reconfigure(encoding="utf-8")
RAW = Path("A:/code/spmm/data/raw/dashboards")
HERE = Path(__file__).resolve().parent
rows = []
for season in (2017, 2019, 2026, 2027):
    d = table(load(f"defend_{season}_Overall")).set_index("CLOSE_DEF_PERSON_ID")
    games = box(season, DATES[season]).GAME_ID.unique()
    hs = []
    for g in games:
        f = RAW / "hustle/games" / str(season) / f"{g}.parquet"
        if f.exists():
            hs.append(pd.read_parquet(f))
    h = pd.concat(hs)
    if season == 2017:
        print("hustle columns:", list(h.columns))
    pid = "personId" if "personId" in h else "PLAYER_ID"
    cs = [c for c in h.columns if c.lower() in ("contestedshots", "contested_shots")][0]
    c2 = [c for c in h.columns if "2pt" in c.lower() or "contested_shots_2pt" in c.lower()]
    c3 = [c for c in h.columns if "3pt" in c.lower() or "contested_shots_3pt" in c.lower()]
    h = h.groupby(pid)[[cs]].sum()[cs]
    j = pd.concat([d.D_FGA.rename("closest"), h.rename("contested")], axis=1).dropna()
    rows.append(dict(season=season, compare="hustle contested shots vs closest-defender attempts", defenders=len(j),
                     total_a=int(j.contested.sum()), total_b=int(j.closest.sum()), equal=int((j.contested == j.closest).sum()),
                     corr=round(j.contested.corr(j.closest), 3)))
    # matchups: a defender's matchup attempts (summed over the attackers he guarded) vs his closest-defender attempts
    if season == 2027:
        ms = [pd.read_parquet(RAW / "matchups/games/2027" / f"{g}.parquet") for g in games
              if (RAW / "matchups/games/2027" / f"{g}.parquet").exists()]
        m = pd.concat(ms)
    else:
        f = HERE / f"flat_boxscorematchupsv3_{season}.csv"
        m = pd.read_csv(f) if f.exists() else None
    if m is not None:
        m = m.groupby("personIdDef")["matchupFieldGoalsAttempted"].sum()
        j = pd.concat([d.D_FGA.rename("closest"), m.rename("matchup")], axis=1).dropna()
        rows.append(dict(season=season, compare="matchup attempts vs closest-defender attempts", defenders=len(j),
                         total_a=int(j.matchup.sum()), total_b=int(j.closest.sum()), equal=int((j.matchup == j.closest).sum()),
                         corr=round(j.matchup.corr(j.closest), 3)))
res = pd.DataFrame(rows)
print(res.to_string())
res.to_csv(HERE / "s9_defender_meaning.csv", index=False)
