"""How a matchup row's counts are credited: by the time the pair was matched, or to whoever is matched with the
attacker at the moment of the shot?  A description of the matchup tables; no rating is scored.

Possessions in a row are split by time (25_matchup_counting.py).  If the counts were split the same way, a row's
shots per matchup possession would not depend on how long the pair was matched.  Three looks, each season 2018-2026:

  by length      the league's field goal attempts, points and turnovers per 100 matchup possessions in rows of
                 under 1, 1 to 3, 3 to 6, 6 to 12 and 12 or more matchup possessions
  main defender  over attacker-games of 20 or more matchup possessions: the share of the attacker's matchup
                 possessions spent against the defender who had the most of them, and that defender's share of the
                 attacker's field goal attempts, points and turnovers
  by group       the same shots per 100 matchup possessions for the defenders who guard the big and for the
                 perimeter defenders (thirds of the height guarded, as 09), regulars only

    .venv/Scripts/python scratch/2026-12-08_wing_defense/44_event_credit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

EDGES = [0, 1, 3, 6, 12, np.inf]
LABELS = ["under 1", "1 to 3", "3 to 6", "6 to 12", "12 or more"]
COUNTS = ("fga", "points", "turnovers", "team_points")


def main() -> int:
    use_utf8()
    one_thread()
    wd.low_priority()
    pd.set_option("display.width", 250)
    length_rows, main_rows, group_rows = [], [], []
    for season in range(2018, 2027):
        pairs = wd.game_matchups(season)
        bucket = pd.cut(pairs.poss, EDGES, labels=LABELS, right=False)
        sums = pairs.groupby(bucket, observed=True)[["poss", *COUNTS]].sum()
        for label, row in sums.iterrows():
            length_rows.append({"season": season, "row length": label, "rows": int((bucket == label).sum()),
                                "share of possessions": row.poss / sums.poss.sum(),
                                **{f"{c} per 100": 100 * row[c] / row.poss for c in COUNTS},
                                "share of shots": row.fga / sums.fga.sum()})
        # the defender with the most of an attacker's matchup possessions in a game
        keys = ["game_id", "attacker_id"]
        totals = pairs.groupby(keys)[["poss", *COUNTS]].transform("sum")
        top = pairs.poss == pairs.groupby(keys).poss.transform("max")
        long = (totals.poss >= 20).to_numpy()
        mine = pairs[top & long]
        of_all = totals[top & long]
        main_rows.append({"season": season, "attacker-games": int(len(mine)),
                          "share of possessions": mine.poss.sum() / of_all.poss.sum(),
                          **{f"share of {c}": mine[c].sum() / of_all[c].sum() for c in COUNTS}})
        # shots charged per 100 matchup possessions by the defender's group
        players = wd.player_seasons(season)
        height = pairs.attacker_id.map(players.height_in)
        ok = height.notna()
        guarded = (height[ok] * pairs.poss[ok]).groupby(pairs.defender_id[ok]).sum() \
            / pairs.poss[ok].groupby(pairs.defender_id[ok]).sum()
        regulars = players.index[players.poss_def >= 1000]
        guarded = guarded.reindex(regulars).dropna()
        cut = guarded.quantile(2 / 3)
        by_defender = pairs.groupby("defender_id")[["poss", *COUNTS]].sum().reindex(guarded.index)
        for name, members in (("guards the big", guarded.index[guarded > cut]),
                              ("perimeter", guarded.index[guarded <= cut])):
            part = by_defender.loc[members].sum()
            group_rows.append({"season": season, "defenders": name, "count": len(members),
                               **{f"{c} per 100": 100 * part[c] / part.poss for c in COUNTS}})
        print(f"{season} done", flush=True)
    length = pd.DataFrame(length_rows)
    print("\nrows by how long the pair was matched in the game: the league's counts per 100 matchup possessions")
    print(length.round(3).to_string(index=False))
    print("\nmean over seasons")
    print(length.drop(columns="season").groupby("row length", sort=False).mean().round(3).to_string())
    main = pd.DataFrame(main_rows)
    print("\nthe defender with the most of an attacker's matchup possessions in a game: his share of the attacker's "
          "possessions and of the attacker's counts")
    print(main.round(3).to_string(index=False))
    print(main.drop(columns="season").mean().round(3).to_string())
    groups = pd.DataFrame(group_rows)
    print("\ncounts charged per 100 of the defender's own matchup possessions, regulars")
    print(groups.round(2).to_string(index=False))
    print(groups.drop(columns="season").groupby("defenders").mean().round(2).to_string())
    length.to_csv(wd.OUT / "event_credit_by_length.csv", index=False)
    main.to_csv(wd.OUT / "event_credit_main_defender.csv", index=False)
    groups.to_csv(wd.OUT / "event_credit_groups.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
