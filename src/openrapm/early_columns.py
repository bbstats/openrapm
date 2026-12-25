"""Box Adj early in a season: columns beside the line that count for less as the season goes on, and nothing from
three quarters of it.

Box Adj's line (second_prior.py, rating_line.py) is fitted on within-season folds that rate a season from three
quarters of its games, so its weights are right for a season that far along.  Read on the first weeks of a season they
trust two things too much (notes/DECISIONS.md, "Box Adj's weights by how much of the season has been played" and "The
rest of Box Adj's line offered an early column", 2026-11-30):

    a hot start on twos     a player's made and missed twos per 100 after 15 games are mostly make-or-miss luck
    games missed            his share of his team's possessions is small because he sat out games, not because of
                            his role: the line and the box-score prior both read the small share as a lesser player

Words used below
    share           the share of a season's regular-season games played so far (data.seasons.share_played)
    fade            g(share) = 1 - share / 0.75 below three quarters of a season, 0 from there on (`fade`)
    early column    one of the line's inputs, or the missed-games gap, times the fade: a column that is there at the
                    start of a season and gone by three quarters of it
    early weight    the weight of an early column.  The line's weight on that input at a given share is its own plus
                    fade x early weight, so the early weight is how much more (or less) the input counts at the first
                    game than at three quarters
    missed-games gap   a player's share of his team's possessions in the games he has played, less his share of all
                    of its possessions (`missed_games_gap`): 0 for a player in every game

Example, the fade: at a tenth of a season g = 1 - 0.10 / 0.75 = 0.867, at a quarter 0.667, at a half 0.333, and 0 at
three quarters and for every finished season, whose ratings never read this module.

Example, the gap: a team plays 10 games of 100 possessions; he plays 5 of them, 60 possessions in each.  His share in
the games he played is 300 / 500 = 0.60, of all of them 300 / 1,000 = 0.30, so his gap is +0.30.

The early weights are fitted where the line's are, on the within-season test through the ridge, but on folds that
rate a season from its season so far and score the rest of it (`openrapm folds --cut`), at a tenth, a quarter and a
half of a season together: `openrapm early-columns` writes each fold's sums over the line's columns and the gap
(rating_line.RatingSums), `faded_sums` turns them into sums over the line's columns and the early columns, and
`rating_line.beside_held` solves the early weights with the line's own weights held as they were fitted.  The line is
not refitted: at three quarters, where it was fitted, every early column is 0 and the rating is the shipped one.

`SETS` names the early columns a build may read (settings.PriorSettings.early_columns_set).  The shipped set is
`missed_games`, the offense's missed-games gap alone (experiment 146, adopted 2026-12-01).  Rated through the real
build, each season of 1997-2026 from its season so far and scored on the rest of it, the gap alone was better than
the rating without it at every share from 0.05 to a half in every era, and the two-point columns added beside it
only in a season's first tenth: step 4's shrink already takes most of a hot start back (notes/DECISIONS.md, "The
build, part 2").  The same columns on the defense end, and the plain share of possessions, did not pass or raised
players who hardly play.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import rating_line
from .swap_test import DEF, OFF

__all__ = ["FULL_SHARE", "GAP", "SETS", "EarlySet", "fade", "missed_games_gap", "with_gap", "base_positions",
           "early_positions", "faded_sums", "extended_line"]

FULL_SHARE = 0.75               # the share of a season from which every early column is 0: where the line was fitted
GAP = "missed_games_gap"        # the gap's column, after the line's inputs
SIDES = ("O", "D")


@dataclass(frozen=True)
class EarlySet:
    """The early columns one build reads."""
    inputs: dict                # {"O", "D"}: the line's inputs that get an early column on that end
    gap: tuple                  # the ends whose missed-games gap gets one


TWOS = ("twos_made_per100", "twos_missed_per100")
SETS = {
    # the candidate of 2026-11-30: the offense's made and missed twos, and the offense's missed-games gap
    "twos_and_missed_games": EarlySet({"O": TWOS, "D": ()}, ("O",)),
    # the two-point columns alone
    "twos": EarlySet({"O": TWOS, "D": ()}, ()),
    # the missed-games gap alone: shipped since 2026-12-01
    "missed_games": EarlySet({"O": (), "D": ()}, ("O",)),
}


def fade(share: float) -> float:
    """g(share): 1 at a season's first game, a straight line down to 0 at `FULL_SHARE` of it, 0 after.

    Example: 0.867 at a tenth of a season, 0.667 at a quarter, 0.333 at a half, 0 at three quarters."""
    return max(0.0, 1.0 - float(share) / FULL_SHARE)


def missed_games_gap(stints: pd.DataFrame, side: str) -> pd.Series:
    """player_id -> his missed-games gap on one end of `stints` (swap_test.season_rows), "O" on offense and "D" on
    defense: his possessions over his team's in the games he played, less his possessions over all of his team's.  A
    player of two teams gets the mean of his gap on each, weighted by his possessions for it, so the games he spent on
    the other team do not count as missed.

    Example: 300 possessions in 5 of his team's 10 games of 100 possessions: 300 / 500 - 300 / 1,000 = +0.30."""
    five, team_column = (OFF, "team_off") if side == "O" else (DEF, "team_def")
    game = stints.game_id.astype(str).to_numpy()
    team = stints[team_column].to_numpy(dtype=np.int64)
    possessions = stints.poss.to_numpy(dtype=float)
    team_game = (pd.DataFrame({"team": team, "game_id": game, "poss": possessions})
                 .groupby(["team", "game_id"]).poss.sum())
    team_all = team_game.groupby(level="team").sum()
    his = (pd.DataFrame({"player_id": stints[five].to_numpy(dtype=np.int64).ravel(), "team": np.repeat(team, 5),
                         "game_id": np.repeat(game, 5), "poss": np.repeat(possessions, 5)})
           .groupby(["player_id", "team", "game_id"], as_index=False).poss.sum())
    his["team_in_game"] = team_game.reindex(pd.MultiIndex.from_frame(his[["team", "game_id"]])).to_numpy()
    per_team = his.groupby(["player_id", "team"]).agg(own=("poss", "sum"), played=("team_in_game", "sum"))
    per_team["all"] = team_all.reindex(per_team.index.get_level_values("team")).to_numpy()
    gap = per_team.own / per_team.played - per_team.own / per_team["all"]
    by_player = per_team.own.groupby(level="player_id")
    return ((gap * per_team.own).groupby(level="player_id").sum() / by_player.sum()).rename(GAP)


def with_gap(frame: pd.DataFrame, stints: pd.DataFrame, side: str) -> pd.DataFrame:
    """`frame`, one side's line inputs by player_id, with his missed-games gap on that end in the column `GAP` after
    them; a player without possessions on that end reads 0."""
    gap = missed_games_gap(stints, side).reindex(frame.index).fillna(0.0)
    return frame.assign(**{GAP: gap.to_numpy(dtype=float)})


def base_positions(n_inputs: int) -> np.ndarray:
    """Where the line's own columns sit in sums written over each end's inputs and its gap: the two fitted parts, the
    offense's `n_inputs`, the defense's `n_inputs`, in the line's order (rating_line.RatingSums)."""
    wide = n_inputs + 1
    return np.concatenate([np.arange(rating_line.FITTED_PARTS), rating_line.FITTED_PARTS + np.arange(n_inputs),
                           rating_line.FITTED_PARTS + wide + np.arange(n_inputs)])


def early_positions(names: list, chosen: EarlySet) -> list:
    """[(end, name, where its column sits in those sums)] for each early column of `chosen`, the offense's first, an
    end's inputs before its gap; `names` are the line's inputs in order."""
    wide = len(names) + 1
    out = []
    for half, side in enumerate(SIDES):
        start = rating_line.FITTED_PARTS + half * wide
        out += [(side, name, start + names.index(name)) for name in chosen.inputs[side]]
        if side in chosen.gap:
            out.append((side, GAP, start + len(names)))
    return out


def faded_sums(sums: rating_line.RatingSums, share: float, names: list, chosen: EarlySet) -> rating_line.RatingSums:
    """One season-so-far fold's sums over [the line's columns, the early columns of `chosen`], from its sums over each
    end's inputs and gap.  An early column is its column times fade(share), one number for the whole fold, and the
    sums are sums of products of columns, so no stint is read again.

    Example: at a quarter of a season the early column on made twos is 0.667 x the made-twos column: its sum of squares
    is 0.444 x that column's, and its product with any of the line's columns 0.667 x that column's."""
    base = base_positions(len(names))
    early = np.array([position for _, _, position in early_positions(names, chosen)], dtype=int)
    at = np.concatenate([base, early])
    times = np.concatenate([np.ones(len(base)), np.full(len(early), fade(share))])
    return rating_line.RatingSums(Q=np.asarray(sums.Q)[np.ix_(at, at)] * times[:, None] * times,
                                  c=sums.c[at] * times, yy=sums.yy, sw=sums.sw)


def extended_line(line: dict, weights: dict, share: float, names: list) -> dict:
    """{"O", "D"}: a season's line for a season at `share`, one more column than `line` (second_prior.
    season_coefficients' arrays, or season_first_stage's): each early weight times fade(share) added to the line's
    weight on its input, and the gap's, 0 on an end without one, in the last column, where `with_gap` puts the gap.

    `weights` is {"O", "D"}: {input or `GAP`: early weight} (second_prior.season_early_weights).

    Example: the line's weight on made twos is +0.30 and the early weight -0.20: at a quarter of a season the weight
    read is 0.30 - 0.667 x 0.20 = +0.167, at three quarters +0.30."""
    g = fade(share)
    out = {}
    for side in SIDES:
        rows = np.asarray(line[side], dtype=float)
        wide = np.column_stack([rows, np.zeros(len(rows))])
        for name, weight in weights[side].items():
            wide[:, len(names) if name == GAP else names.index(name)] += g * float(weight)
        out[side] = wide
    return out
