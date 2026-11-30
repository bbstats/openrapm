"""Read-only helpers: the two per-player numbers of the pass registered at the end of notes/DECISIONS.md, "The rest of
Box Adj's line offered an early column", computed the same way for a test's fit games (early_sums.py --fourth) and for
the season in progress (rate_2027.py).

    tier_of   each player's tier by his rank in offensive possessions in the games read: top 30, 31-90, 91-150,
              151-300, 301 and beyond (0 to 4); a player without offensive possessions is in the last
    gap       the missed-games gap on one end: his share of his team's possessions in the games he played on that end,
              less his share of all of his team's possessions in the games read.  0 for a player in every game.  A
              player of two teams gets the possession-weighted mean of his gap on each, so the games he spent on the
              other team are not counted as missed.

Example: a team plays 10 games of 100 possessions; he plays 5 of them, 60 possessions in each: his share in the games
he played is 300 / 500 = 0.60, of all of them 300 / 1,000 = 0.30, so his gap is +0.30.
"""
import numpy as np
import pandas as pd

TIERS = [(1, 30), (31, 90), (91, 150), (151, 300), (301, 10 ** 9)]
TIER_NAMES = ["top30", "31_90", "91_150", "151_300", "301_up"]
FIVE = {"O": [f"o{i}" for i in range(1, 6)], "D": [f"d{i}" for i in range(1, 6)]}


def _long(stints: pd.DataFrame, side: str) -> pd.DataFrame:
    five = [c for c in stints.columns if c.startswith("o") and c[1:].isdigit()] if side == "O" else \
        [c for c in stints.columns if c.startswith("d") and c[1:].isdigit()]
    if len(five) != 5:
        from openrapm.swap_test import DEF, OFF
        five = OFF if side == "O" else DEF
    team = "team_off" if side == "O" else "team_def"
    return pd.DataFrame({"player_id": stints[five].to_numpy(dtype=np.int64).ravel(),
                         "team": np.repeat(stints[team].to_numpy(dtype=np.int64), 5),
                         "game_id": np.repeat(stints.game_id.astype(str).to_numpy(), 5),
                         "poss": np.repeat(stints.poss.to_numpy(float), 5)})


def tier_of(stints: pd.DataFrame, ids) -> pd.Series:
    """player_id -> tier 0 to 4 for `ids`, by offensive possessions in `stints`."""
    poss = _long(stints, "O").groupby("player_id").poss.sum().reindex(ids).fillna(0.0)
    rank = poss.rank(ascending=False, method="first")
    tier = pd.Series(len(TIERS) - 1, index=poss.index, dtype=int)
    for number, (low, high) in enumerate(TIERS):
        tier[(rank >= low) & (rank <= high) & (poss > 0)] = number
    return tier


def gap(stints: pd.DataFrame, side: str, ids) -> pd.Series:
    """player_id -> the missed-games gap on `side` for `ids`, 0 for a player without possessions there."""
    long = _long(stints, side)
    team_game = (stints.assign(team=stints["team_off" if side == "O" else "team_def"].astype(np.int64),
                               game_id=stints.game_id.astype(str))
                 .groupby(["team", "game_id"]).poss.sum())
    team_all = team_game.groupby(level="team").sum()
    his = long.groupby(["player_id", "team", "game_id"]).poss.sum().reset_index()
    his["team_in_game"] = team_game.reindex(pd.MultiIndex.from_frame(his[["team", "game_id"]])).to_numpy()
    per_team = his.groupby(["player_id", "team"]).agg(own=("poss", "sum"), played=("team_in_game", "sum"))
    per_team["all"] = team_all.reindex(per_team.index.get_level_values("team")).to_numpy()
    per_team["gap"] = per_team.own / per_team.played - per_team.own / per_team["all"]
    out = per_team.groupby(level="player_id").apply(lambda g: np.average(g.gap, weights=g.own))
    return out.reindex(ids).fillna(0.0)
