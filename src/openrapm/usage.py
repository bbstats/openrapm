"""Usage RAPM: which of the five on offense used each play.

Each player gets one score.  On a play, the chance each of the five on the floor used it is exp(score) over the
five exp(score)s' total, so a fit only ever compares the five on the floor.  Counts per lineup are all the fit needs,
and the stint files hold each lineup slot's counts (slot k = the k-th player of the lineup sorted by id).  Two ways of
counting a player's plays:
    lineup_counts   a field-goal attempt or 0.44 of a free throw, the usage% convention, from the shooter counters
                    (design.SLOT_COUNTERS); no turnovers.  Checks 168 and 169
    credit_counts   x assists + (1 - x) assisted makes + unassisted attempts + play-ending free-throw trips +
                    turnovers, from the usage counters (stint_parser.USAGE_COUNTERS): an assisted make split between
                    passer and shooter, x the passer's share

Within one season a whole team's scores can shift together without changing a single prediction, because the
five on the floor are always teammates.  Two ways of settling it:
    roster average   the ridge toward 0 puts each team's roster average near league average
    plays average    each team's scores shifted so its plays-weighted average score is 0 (`plays_average`)
Mid-season trades link teams, weakly.

scripts/checks/168_usage_rapm.py prints a season's table; 169_usage_movers.py tests the scores on players who
changed teams over the summer.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

FT_WEIGHT = 0.44
RIDGE = 2.0
SLOTS = range(1, 6)
# the passer's share of an assisted make on the site's rUSG: check 171, a straight line from box rates to offense RAPM
# on the other half of each season's games, gave 0.326, standard error 0.010, and 0.317, 0.324, 0.327 by era
PASSER_SHARE = 0.33


def lineup_counts(season: int, phase: str = "RS", stints_dir: str = "data/stints"):
    """Every stint's offense, both sides stacked: the five player ids, and each one's plays."""
    stints = pd.read_parquet(f"{stints_dir}/{season}_{phase}.parquet")
    lineups, counts = [], []
    for side in "ha":
        lineups.append(stints[[f"{side}{k}" for k in SLOTS]].to_numpy(np.int64))
        counts.append(np.stack([stints[f"fg2a_s{k}_{side}"] + stints[f"fg3a_s{k}_{side}"]
                                + FT_WEIGHT * stints[f"fta_s{k}_{side}"] for k in SLOTS], axis=1))
    lineup, used = np.vstack(lineups), np.vstack(counts).astype(float)
    keep = used.sum(1) > 0
    return lineup[keep], used[keep]


def credit_counts(stints: pd.DataFrame, x: float):
    """Usage with an assisted make split between passer and shooter (the owner, 2026-12-18): each player's plays are
        x * assists + (1 - x) * assisted makes + unassisted field-goal attempts + free-throw trips + turnovers
    where unassisted attempts are every attempt less the assisted makes, so every miss is the shooter's (the feed never
    says whether a miss came off a pass), and a trip is one that ends a play (stint_parser.USAGE_COUNTERS).  Each
    stint's offense, both sides stacked: the five player ids and each one's plays.  Needs stints parsed with the usage
    counters.

    Example: a point guard's assist on a teammate's corner three at x = 0.3 is 0.3 of a play for him and 0.7 for
    the shooter; a missed corner three is 1 play for the shooter."""
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"x is the passer's share of an assisted make, between 0 and 1, not {x}")
    if "ast_s1_h" not in stints.columns:
        raise ValueError("these stints have no usage counters: parse them again (stint_parser.USAGE_COUNTERS)")
    lineups, counts = [], []
    for side in "ha":
        lineups.append(stints[[f"{side}{k}" for k in SLOTS]].to_numpy(np.int64))
        per_slot = []
        for k in SLOTS:
            col = lambda name: stints[f"{name}_s{k}_{side}"].to_numpy(float)
            attempts = col("fg2a") + col("fg3a")
            per_slot.append(x * col("ast") + (1.0 - x) * col("afgm") + (attempts - col("afgm")) + col("trip")
                            + col("tov"))
        counts.append(np.stack(per_slot, axis=1))
    lineup, used = np.vstack(lineups), np.vstack(counts)
    keep = used.sum(1) > 0
    return lineup[keep], used[keep]


def fit(lineup: np.ndarray, used: np.ndarray, ridge: float = RIDGE) -> pd.DataFrame:
    """One score per player: log loss of who used each play, plus a ridge toward 0."""
    ids, flat = np.unique(lineup.ravel(), return_inverse=True)
    slot = flat.reshape(lineup.shape)
    n_players, plays = len(ids), used.sum(1)

    def loss_and_grad(score):
        s = score[slot]
        top = s.max(1, keepdims=True)
        e = np.exp(s - top)
        total = e.sum(1, keepdims=True)
        loss = (plays * (top + np.log(total)).ravel()).sum() - (used * s).sum() + ridge * (score ** 2).sum()
        per_slot = plays[:, None] * (e / total) - used
        grad = np.bincount(slot.ravel(), weights=per_slot.ravel(), minlength=n_players) + 2 * ridge * score
        return loss, grad

    result = minimize(loss_and_grad, np.zeros(n_players), jac=True, method="L-BFGS-B",
                      options={"maxiter": 5000, "gtol": 1e-7})
    if not result.success:
        raise RuntimeError(f"usage fit did not converge: {result.message}")
    on_floor = np.bincount(slot.ravel(), weights=np.repeat(plays, 5), minlength=n_players)
    his = np.bincount(slot.ravel(), weights=used.ravel(), minlength=n_players)
    return pd.DataFrame({"player_id": ids, "score": result.x, "plays_on_floor": on_floor, "his_plays": his,
                         "raw_share": his / on_floor})


def usage_with_average(score, on_floor):
    """Share of plays with four average teammates; average is weighted by plays on the floor, so it is 20%."""
    weight = np.exp(np.asarray(score, dtype=float))
    average = (np.asarray(on_floor) * weight).sum() / np.asarray(on_floor).sum()
    shares = weight / (weight + 4 * average)
    return pd.Series(shares, index=score.index) if isinstance(score, pd.Series) else shares


def player_teams(season: int, box_dir: str = "data/raw/box", cache_dir: str = "data/cache") -> pd.DataFrame:
    """Each player's regular-season team by most games (team id, stable through a relocation), team count, name."""
    cache = Path(cache_dir) / f"usage_teams_{season}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    box = pd.concat([pd.read_parquet(f, columns=["gameId", "teamId", "personId", "firstName", "familyName"])
                     for f in sorted(glob.glob(f"{box_dir}/{season}/002*.parquet"))])
    games = box.groupby(["personId", "teamId"]).size().rename("games").reset_index()
    main = games.sort_values("games", ascending=False).drop_duplicates("personId")
    teams = main.set_index("personId")[["teamId"]].rename(columns={"teamId": "team_id"})
    teams["n_teams"] = games.groupby("personId").size()
    names = box.groupby("personId")[["firstName", "familyName"]].last()
    teams = teams.join(names).rename_axis("player_id").reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    teams.to_parquet(cache, index=False)
    return teams


def plays_average(table: pd.DataFrame) -> pd.Series:
    """Scores shifted so each team's plays-weighted average score is 0; `table` has score, plays_on_floor,
    team_id."""
    weighted = table["score"] * table["plays_on_floor"]
    shift = weighted.groupby(table["team_id"]).sum() / table["plays_on_floor"].groupby(table["team_id"]).sum()
    return table["score"] - table["team_id"].map(shift)


def site_usage(stints: pd.DataFrame, x: float = PASSER_SHARE) -> dict:
    """{player_id: usage with four average teammates}, the site's rUSG: one season's stints counted by `credit_counts`
    at x, fitted by `fit`, read by `usage_with_average`.

    Example: 2027 to 2026-12-18, Luka Dončić 0.392, Victor Wembanyama 0.371."""
    lineup, used = credit_counts(stints, x)
    table = fit(lineup, used)
    shares = usage_with_average(table["score"].to_numpy(), table["plays_on_floor"].to_numpy())
    return {int(player): float(share) for player, share in zip(table["player_id"], shares)}
