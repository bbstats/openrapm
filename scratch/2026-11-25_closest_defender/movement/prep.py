"""The 2015-16 regular-season attempts to label: every field-goal attempt (the pipeline's table), with its blocker
and shooting fouler from the play-by-play, and every shooting-foul trip without a field-goal attempt.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/prep.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.data.config import load_config
from openrapm.data.creation_counts import season_shots

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared"


def main():
    cfg = load_config()
    shots, _ = season_shots(2016, cfg)
    shots = shots[shots.phase == "RS"].copy()
    F = pd.read_parquet(SHARED / "floor_2016_RS.parquet")
    F = F.sort_values(["game_id", "action_id"]).reset_index(drop=True)

    # blockers: blank-type rows with BLOCK in the description, sharing action_number with the miss
    blk = F[(F.action_type == "") & F.description.str.contains("BLOCK", na=False)]
    blk = blk.drop_duplicates(["game_id", "action_number"])[["game_id", "action_number", "person_id"]]
    shots = shots.merge(blk.rename(columns={"person_id": "blocker"}), on=["game_id", "action_number"], how="left")

    # shooting fouls: the first free throw after the foul at the same clock, by the other team, names the fouled man
    trips, and1 = [], []
    for gid, g in F.groupby("game_id", sort=False):
        a = g.reset_index(drop=True)
        idx = np.flatnonzero((a.action_type == "Foul").to_numpy() & a.sub_type.str.startswith("Shooting").to_numpy())
        for i in idx:
            f = a.iloc[i]
            j = i + 1
            ft = None
            while j < len(a) and a.at[j, "period"] == f.period and a.at[j, "clock_s"] == f.clock_s:
                if a.at[j, "action_type"] == "Free Throw" and a.at[j, "team_id"] != f.team_id:
                    ft = a.iloc[j]
                    break
                j += 1
            if ft is None:
                continue
            st = ft.sub_type
            n = 1 if "1 of 1" in st else (3 if "of 3" in st else 2)
            # an and-one: a made shot by the fouled man at the same clock (the foul is logged after it)
            prev = a.iloc[max(0, i - 6):i]
            mk = prev[(prev.action_type == "Made Shot") & (prev.person_id == ft.person_id)
                      & (prev.period == f.period) & (prev.clock_s - f.clock_s).abs().le(1)]
            if n == 1 and len(mk):
                and1.append(dict(game_id=gid, action_number=int(mk.iloc[-1].action_number), fouler=int(f.person_id)))
            elif n >= 2:
                trips.append(dict(game_id=gid, action_number=int(f.action_number), period=int(f.period),
                                  clock=float(f.clock_s), shooter=int(ft.person_id), team=int(ft.team_id),
                                  fouler=int(f.person_id), value=n, made=-1, kind="trip"))
    and1 = pd.DataFrame(and1).drop_duplicates(["game_id", "action_number"])
    shots = shots.merge(and1, on=["game_id", "action_number"], how="left")
    shots["kind"] = "fga"
    print("and_one shots", int(shots.and_one.sum()), "with a fouler found", int(shots.fouler.notna().sum()),
          "both", int((shots.and_one.eq(1) & shots.fouler.notna()).sum()))
    print("blocked", int(shots.blocker.notna().sum()), "of misses", int((shots.made == 0).sum()))
    T = pd.DataFrame(trips)
    print("trips without a field-goal attempt", len(T), T.value.value_counts().to_dict())
    keep = ["game_id", "action_number", "kind", "period", "clock", "shooter", "team", "made", "value", "x", "y",
            "spot", "context", "assisted", "and_one", "blocker", "fouler", "seconds_in"]
    out = pd.concat([shots[keep], T], ignore_index=True)
    out.to_parquet(HERE / "inputs_2016.parquet", index=False)
    print("wrote", len(out), "rows,", out.game_id.nunique(), "games")


if __name__ == "__main__":
    main()
