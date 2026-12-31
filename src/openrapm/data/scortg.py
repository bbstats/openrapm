"""ScoRtg: a scorer's offense from two box-score numbers, in points per 100 possessions.

The owner, 2026-12-31: "the simplest, most robust metric that best predicts offensive OpenRAPM ... 2 inputs: relative
TS% and TS att per 100.  Call it ScoRtg."  No rating reads it.

    ScoRtg          = (relative TS% + TS att per 100 - 20) / 5
    relative TS%    = his true shooting % less the league's that season, in percentage points
    TS att per 100  = 100 x TS att / his offensive possessions
    TS att          = field-goal attempts + 0.44 x free-throw attempts

Regular season and playoffs together, from the game logs, nothing padded.  Over the 10,160 player-seasons of 1997 to
2026 with 1,000 possessions or more, weighted by possessions, it correlates 0.730 with offensive OpenRAPM; the best
unrounded weights of the same two inputs, 0.173 and 0.234, reach 0.736 (notes/DECISIONS.md, "Check: ScoRtg").

Example: Shai Gilgeous-Alexander, 2026: 7.2 + 33.4 - 20 = 20.6, over 5: +4.1.
"""
from __future__ import annotations

import pandas as pd

FREE_THROW_WEIGHT = 0.44
AVERAGE_ATTEMPTS = 20.0          # the league's true shooting attempts per 100 possessions a player, 19.6 to 20.1
DIVISOR = 5.0


def scortg(box: pd.DataFrame, possessions: dict) -> dict:
    """{player_id: ScoRtg} from one season's per-game box rows (`box_scores.box_from_gamelog`) and {player_id: his
    offensive possessions}.  The league's TS% is over every row of `box`.  A player without possessions or a true
    shooting attempt has none and is left out."""
    makes = box["fg2m"] + box["fg3m"]
    shots = makes + box["fg2_miss"] + box["fg3_miss"]
    attempts = shots + FREE_THROW_WEIGHT * (box["ftm"] + box["ft_miss"])
    totals = pd.DataFrame({"attempts": attempts, "points": box["pts"]}).groupby(box["player_id"]).sum()
    league = 50.0 * totals["points"].sum() / totals["attempts"].sum()
    out = {}
    for row in totals[totals["attempts"] > 0].itertuples():
        his = float(possessions.get(int(row.Index), 0.0))
        if his > 0:
            relative = 50.0 * row.points / row.attempts - league
            out[int(row.Index)] = (relative + 100.0 * row.attempts / his - AVERAGE_ATTEMPTS) / DIVISOR
    return out
