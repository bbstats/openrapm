"""The stand-in for the NBA's per-game matchup table (2017-18 on), built from the tracking: per game and
attacker-defender pair, half-court seconds and time share under both rules, the attacker's attempts with that
defender assigned at the release (rule B), and with him the true closest defender.  Also how fragile the rule is.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/pairs_table.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40)


def main():
    P = pd.read_parquet(TAB / "pairs.parquet")
    W = P.pivot_table(index=["game_id", "attacker", "defender"], columns="rule", values="secs", fill_value=0)
    W.columns = [f"secs_{c}" for c in W.columns]
    for r in ("A", "B"):
        W[f"share_{r}"] = W[f"secs_{r}"] / W.groupby(level=[0, 1])[f"secs_{r}"].transform("sum")
    X = pd.read_parquet(TAB / "shots_clean.parquet")
    a = X.groupby(["game_id", "shooter", "guardB_rel"]).size().rename("fga_assigned_at_release_B")
    c = X.groupby(["game_id", "shooter", "d1"]).size().rename("fga_closest_true")
    a.index.names = c.index.names = ["game_id", "attacker", "defender"]
    W = W.join(a, how="left").join(c, how="left").fillna({"fga_assigned_at_release_B": 0, "fga_closest_true": 0})
    W.reset_index().to_parquet(TAB / "pairs_game.parquet", index=False)
    print("pairs", len(W), "attacker-games", W.groupby(level=[0, 1]).ngroups)
    # fragility: the two rules' top defender per attacker-game, and the time shares
    g = W.groupby(level=[0, 1])
    topA = g.secs_A.idxmax().map(lambda t: t[2])
    topB = g.secs_B.idxmax().map(lambda t: t[2])
    tot = g.secs_B.sum()
    m = tot >= 120
    print("attacker-games with 2+ minutes of half-court play:", int(m.sum()))
    print("same top defender under both rules:", round((topA[m] == topB[m]).mean(), 3))
    print("correlation of pair time shares, rule A vs B:", round(W[["share_A", "share_B"]].corr().iloc[0, 1], 3))
    print("top defender's time share, rule B, median:", round(g.share_B.max()[m].median(), 3))
    # how the per-game pair table predicts the true closest defender on the attacker's attempts
    j = W[W.fga_closest_true > 0]
    print("attempts whose true closest defender is the attacker's top time-share defender that game:",
          round((W.fga_closest_true * (W.share_B == g.share_B.transform("max"))).sum() / W.fga_closest_true.sum(), 3))
    print("correlation across pairs, time share B vs share of the attacker's attempts with that defender closest:",
          round(np.corrcoef(W.share_B[W.groupby(level=[0, 1]).fga_closest_true.transform("sum") > 0],
                            (W.fga_closest_true / W.groupby(level=[0, 1]).fga_closest_true.transform("sum"))[
                                W.groupby(level=[0, 1]).fga_closest_true.transform("sum") > 0])[0, 1], 3))


if __name__ == "__main__":
    main()
