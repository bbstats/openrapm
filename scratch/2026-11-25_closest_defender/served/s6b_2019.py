"""Why the 2018-19 defender counts exceed the opponents' box-score attempts (saved answers only)."""
import sys

import pandas as pd

from ask import load, table
from truth import DATES, box

sys.stdout.reconfigure(encoding="utf-8")
for season in (2019, 2026, 2027):
    t = table(load(f"defend_{season}_Overall"))
    bx = box(season, DATES[season])
    team_of = bx.set_index("PLAYER_ID")["TEAM_ID"]
    t = t.assign(team=t.CLOSE_DEF_PERSON_ID.map(team_of))
    per = t.groupby("team")[["D_FGM", "D_FGA", "GP"]].agg({"D_FGM": "sum", "D_FGA": "sum", "GP": "max"})
    opp = bx.drop_duplicates("TEAM_ID").set_index("TEAM_ID")
    shots_by = bx.groupby("TEAM_ID")[["FGA", "FGM"]].sum()
    per["opp_FGA"] = shots_by.reindex(opp.OPP_ID.reindex(per.index).values).FGA.values
    per["opp_FGM"] = shots_by.reindex(opp.OPP_ID.reindex(per.index).values).FGM.values
    per["game"] = opp.GAME_ID.reindex(per.index).values
    per["diff"] = per.D_FGA - per.opp_FGA
    print(season)
    print(per.sort_values("game").to_string())
    print("GP values in the table:", t.GP.value_counts().to_dict())
