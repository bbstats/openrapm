"""Does the same arithmetic hold in 2026-27?  For 3 dates: are the served counts whole numbers, do the four bands
add up to the total, does the total equal the box score, and do the defenders' counts add up to the field-goal
attempts of the date?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/check_2027.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ask import load, table  # noqa: E402
from pull import BANDS, CATS, DATES_2027  # noqa: E402

from openrapm.data.config import load_config  # noqa: E402
from openrapm.data.ingest import load_gamelog  # noqa: E402

gl = load_gamelog(2027, "RS", load_config())
gl["date"] = pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")
floor = pd.read_parquet(HERE.parent / "shared" / "floor_2027_RS.parquet",
                        columns=["game_id", "action_type", "person_id", "shot_value"])
rows = []
for date in DATES_2027:
    sh = {k: table(load(f"2027/{date}/shot__{k}")) for k in BANDS}
    de = {k: table(load(f"2027/{date}/defend__{k}")) for k in CATS}
    if any(v is None for v in sh.values()) or any(v is None for v in de.values()):
        print(date, "not pulled")
        continue
    box = gl[gl.date == date].groupby("PLAYER_ID")[["FGA", "FGM", "FG3A", "FG3M"]].sum()
    tot = sh["all"].set_index("PLAYER_ID")
    num = pd.concat([sh[k][["FGA", "FGM", "FG2A", "FG3A"]] for k in BANDS])
    whole = np.allclose(num.values, np.round(num.values))
    bands = sum(sh[k].set_index("PLAYER_ID")[["FGA", "FGM", "FG3A", "FG3M"]].reindex(tot.index).fillna(0)
                for k in ["b0_2", "b2_4", "b4_6", "b6p"])
    j = box.join(tot[["FGA", "FGM", "FG3A", "FG3M"]], rsuffix="_served", how="outer").fillna(0)
    games = gl[gl.date == date].GAME_ID.unique()
    f = floor[floor.game_id.isin(games) & floor.action_type.isin(["Made Shot", "Missed Shot"])]
    dov = de["overall"]
    dtwo, dthree = de["two"].set_index("CLOSE_DEF_PERSON_ID"), de["three"].set_index("CLOSE_DEF_PERSON_ID")
    ov = dov.set_index("CLOSE_DEF_PERSON_ID")
    rows.append(dict(
        date=date, games=len(games), shooters=len(tot), counts_whole_numbers=whole,
        bands_add_to_total=float(((bands[["FGA", "FGM", "FG3A", "FG3M"]] == tot[["FGA", "FGM", "FG3A", "FG3M"]])
                                  .all(1)).mean()),
        band_share_0_2=float(sh["b0_2"].FGA.sum() / tot.FGA.sum()),
        band_share_2_4=float(sh["b2_4"].FGA.sum() / tot.FGA.sum()),
        band_share_4_6=float(sh["b4_6"].FGA.sum() / tot.FGA.sum()),
        band_share_6p=float(sh["b6p"].FGA.sum() / tot.FGA.sum()),
        total_equals_box_FGA=float((j.FGA == j.FGA_served).mean()),
        total_equals_box_FGM=float((j.FGM == j.FGM_served).mean()),
        box_FGA=int(j.FGA.sum()), served_FGA=int(j.FGA_served.sum()),
        pbp_FGA_in_shared_floor=len(f), pbp_games_in_floor=f.game_id.nunique(),
        defender_overall_sum=int(dov.D_FGA.sum()),
        defender_two_plus_three_eq_overall=float(
            (dtwo.FG2A.reindex(ov.index).fillna(0) + dthree.FG3A.reindex(ov.index).fillna(0) == ov.D_FGA).mean()),
        defender_lt6_sum=int(de["lt6"].FGA_LT_06.sum()), defender_gt15_sum=int(de["gt15"].FGA_GT_15.sum())))
r = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(r.T.to_string())
r.to_csv(HERE / "check_2027.csv", index=False)
