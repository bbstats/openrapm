"""Is Period honored on the two endpoints?  The four quarters' counts must add up to the game's, and each quarter must
match the play-by-play's count of that quarter.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/period_check.py
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import load, table  # noqa: E402
from pull import chosen_dates  # noqa: E402

date = chosen_dates()[0]
shots = pd.read_parquet(HERE / "shots_2015.parquet")
day = shots[shots.date == date]


def get(kind, q=""):
    t = table(load(f"2015/{date}/{kind}{'_q' + q if q else ''}"))
    return t


out = []
for kind, idc, fga in [("shot__all", "PLAYER_ID", "FGA"), ("shot__b0_2", "PLAYER_ID", "FGA"),
                       ("defend__overall", "CLOSE_DEF_PERSON_ID", "D_FGA"),
                       ("defend__two", "CLOSE_DEF_PERSON_ID", "FG2A")]:
    whole = get(kind).set_index(idc)[fga]
    qs = [get(kind, q) for q in "1234"]
    if any(q is None for q in qs):
        print(kind, "a quarter is missing")
        continue
    qsum = sum(q.set_index(idc)[fga].reindex(whole.index).fillna(0) for q in qs)
    same_as_whole = [(q.set_index(idc)[fga].reindex(whole.index).fillna(0) == whole).mean() for q in qs]
    row = dict(kind=kind, players=len(whole), whole_total=int(whole.sum()),
               quarters=[int(q[fga].sum()) for q in qs], quarters_sum=int(qsum.sum()),
               players_quarters_add_up=float((qsum == whole).mean()),
               quarter_equals_whole_share=[round(x, 3) for x in same_as_whole])
    if kind == "shot__all":
        pbp = day.groupby(["shooter", "period"]).size().unstack(fill_value=0)
        for i, q in enumerate(qs):
            s = q.set_index(idc)[fga]
            p = pbp.get(i + 1, pd.Series(dtype=float)).reindex(s.index).fillna(0)
            row[f"q{i + 1}_matches_pbp"] = float((s == p).mean())
    out.append(row)
for r in out:
    print(r)
pbp_q = day.groupby("period").size()
print("play-by-play FGA by period that date:", pbp_q.to_dict(), "total", len(day))
