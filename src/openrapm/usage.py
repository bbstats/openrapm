"""Usage RAPM: which of the five on offense used each play.

Each player gets one score.  On a play, the chance each of the five on the floor used it is exp(score) over the
five exp(score)s' total, so a fit only ever compares the five on the floor.  A play is a field-goal attempt or
0.44 of a free throw, the usage% convention.  Turnovers are not in: the stint files keep them per team, not per
player.  Counts per lineup are all the fit needs, and the stint files hold each lineup slot's attempts
(design.SLOT_COUNTERS, slot k = the k-th player of the lineup sorted by id).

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
    return weight / (weight + 4 * average)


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
