"""Whether a season's per-game matchup files count the way the others do: a change in how the league records a
matchup possession between seasons would change what a share of matchup possessions means.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/25_matchup_counting.py 2018 2019 2020

For each season: games on disk, matchup possessions a team-game, the share of pairs whose possessions are a whole
number, the share of pairs under one possession, pairs a team-game, and the mean share of a defender's game spent on
the attacker he guarded most.  Added 2026-12-08 for the owner's question of how a matchup is known: the
matchup possessions of a game over the possessions played in it (the stints; 5 means every attacker has one defender
at a time), and, within an attacker's game of 20 or more matchup possessions, the correlation of each defender's
share of his matchup possessions with the defender's share of his matchup seconds (1 means a possession is split
among the defenders by time).
"""
import importlib
import sys

import numpy as np
import pandas as pd

import wd

floor = importlib.import_module("30_floor_or_assignment")


def main() -> int:
    rows = []
    for season in (int(a) for a in sys.argv[1:]):
        pairs = wd.game_matchups(season)
        team_games = pairs.groupby(["game_id", "attacker_team_id"]).poss.sum()
        whole = ((pairs.poss - pairs.poss.round()).abs() < 1e-9).mean()
        by_defender = pairs.groupby(["game_id", "defender_id"]).poss
        most = (by_defender.max() / by_defender.sum())[by_defender.sum() >= 20]
        stints = floor.season_stints(season)
        played = stints.groupby("game_id").poss_h.sum() + stints.groupby("game_id").poss_a.sum()
        paired = pairs.groupby("game_id").poss.sum()
        of_attacker = pairs.groupby(["game_id", "attacker_id"])
        share_poss = (pairs.poss / of_attacker.poss.transform("sum")).to_numpy()
        share_seconds = (pairs.seconds / of_attacker.seconds.transform("sum")).to_numpy()
        keep = np.isfinite(share_poss) & np.isfinite(share_seconds) & (of_attacker.poss.transform("sum") >= 20).to_numpy()
        rows.append({"season": season, "games": pairs.game_id.nunique(), "poss_a_team_game": team_games.mean(),
                     "pairs_a_team_game": len(pairs) / len(team_games), "share_whole_numbers": whole,
                     "share_under_one": (pairs.poss < 1).mean(), "seconds_a_possession": pairs.seconds.sum() / pairs.poss.sum(),
                     "share_on_most_guarded": most.mean(),
                     "poss_a_possession_played": (paired / played.reindex(paired.index)).mean(),
                     "split_by_time": np.corrcoef(share_poss[keep], share_seconds[keep])[0, 1]})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
