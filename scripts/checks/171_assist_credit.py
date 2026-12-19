"""The passer's share of an assisted make, from a straight line between box rates and offense RAPM (the owner,
2026-12-18: "lets just do a real quick linear regression of turnovers * X1, points from unassisted FGmakes * X2, assists
* X3, points from assisted FGmakes * X4, OREB * X5, whatever I missed that is very mutually exclusive of this * Xn and
then assists frac = X3/(X3+X4/(avg points on one assisted fgmake)) roughly").

Each finished season's games are split in its two stored halves (stints `half`).  For a player and a half:
    the rates     per 100 of his offensive possessions in that half: turnovers, points from unassisted makes, assists,
                  points from assisted makes, offensive rebounds, missed field-goal attempts, made free throws, missed
                  free throws (makes and misses from the play-by-play's shots,
                  data/event_counts/<season>_creation_shots, the rest from the box scores)
    the target    his offense RAPM fitted on the OTHER half's stints alone (points per 100 possessions, offense and
                  defense players each a column, ridge `PENALTY`), so his own made shots never reach his target
Each rate and the target are centered within season, weighted; one weighted least squares over every player-half of
1997-2026, weight the smaller of his two halves' possessions, players with `MIN_POSSESSIONS` or more in both.

The passer's share: X4 is per point of assisted makes, so one assisted make is worth X4 x the league's points per
assisted make, and the share is X3 / (X3 + X4 x points per assisted make).  Standard errors: clustered by player for the
coefficients; for the share, the spread of the 30 leave-one-season-out shares (jackknife).

    python scripts/checks/171_assist_credit.py
"""
import glob
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import statsmodels.api as sm

SEASONS = range(1997, 2027)
PENALTY = 3000.0
MIN_POSSESSIONS = 500
RATES = ["turnovers", "unassisted_points", "assists", "assisted_points", "offensive_rebounds", "missed_shots",
         "free_throws_made", "free_throws_missed"]
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))


def offense_rapm(stints: pd.DataFrame) -> pd.Series:
    """player_id -> offense RAPM on these stints: points per 100 possessions on offense players' and defense players'
    columns, weighted by possessions, ridge PENALTY, the mean taken out."""
    rows = []
    for off, dfn, poss, pts in (("h", "a", "poss_h", "pts_h"), ("a", "h", "poss_a", "pts_a")):
        part = stints[stints[poss] > 0]
        rows.append(pd.DataFrame({"poss": part[poss].to_numpy(float), "y": 100 * part[pts].to_numpy(float)
                                  / part[poss].to_numpy(float),
                                  **{f"o{k}": part[f"{off}{k}"].to_numpy() for k in range(1, 6)},
                                  **{f"d{k}": part[f"{dfn}{k}"].to_numpy() for k in range(1, 6)}}))
    rows = pd.concat(rows, ignore_index=True)
    ids = np.unique(rows[[f"{e}{k}" for e in "od" for k in range(1, 6)]].to_numpy())
    at = {pid: i for i, pid in enumerate(ids)}
    n = len(ids)
    r = np.repeat(np.arange(len(rows)), 10)
    c = np.concatenate([[at[p] for p in rows[f"o{k}"]] for k in range(1, 6)] +
                       [[n + at[p] for p in rows[f"d{k}"]] for k in range(1, 6)])
    r = np.concatenate([np.arange(len(rows))] * 10)
    x = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), 2 * n))
    w = rows.poss.to_numpy()
    y = rows.y.to_numpy() - np.average(rows.y, weights=w)
    xtw = x.T.multiply(w)
    b = np.linalg.solve((xtw @ x).toarray() + PENALTY * np.eye(2 * n), xtw @ y)
    return pd.Series(b[:n], index=ids)


def season_rows(season: int) -> pd.DataFrame:
    stints = pd.read_parquet(f"data/stints/{season}_RS.parquet")
    half_of = stints.drop_duplicates("game_id").set_index("game_id")["half"]
    shots = pd.read_parquet(f"data/event_counts/{season}_creation_shots.parquet",
                            columns=["game_id", "phase", "shooter", "made", "value", "assisted"])
    shots = shots[shots.phase == "RS"]
    shots["half"] = shots.game_id.map(half_of)
    shots["unassisted_points"] = shots.value * shots.made * (1 - shots.assisted)
    shots["assisted_points"] = shots.value * shots.made * shots.assisted
    shots["assisted_makes"] = shots.made * shots.assisted
    shots["missed_shots"] = 1 - shots.made
    from_shots = shots.groupby(["shooter", "half"])[["unassisted_points", "assisted_points", "assisted_makes",
                                                     "missed_shots"]].sum()
    from_shots.index.names = ["player_id", "half"]
    box = pd.concat([pd.read_parquet(f, columns=["gameId", "personId", "assists", "turnovers", "reboundsOffensive",
                                                 "freeThrowsMade", "freeThrowsAttempted"])
                     for f in sorted(glob.glob(f"data/raw/box/{season}/002*.parquet"))])
    box["half"] = box.gameId.map(half_of)
    box = box.dropna(subset=["half"])
    box["free_throws_missed"] = box.freeThrowsAttempted - box.freeThrowsMade
    from_box = box.rename(columns={"personId": "player_id", "reboundsOffensive": "offensive_rebounds",
                                   "freeThrowsMade": "free_throws_made"}).groupby(["player_id", "half"])[
        ["assists", "turnovers", "offensive_rebounds", "free_throws_made", "free_throws_missed"]].sum()
    possessions = []
    for side, poss in (("h", "poss_h"), ("a", "poss_a")):
        for k in range(1, 6):
            possessions.append(pd.DataFrame({"player_id": stints[f"{side}{k}"], "half": stints.half,
                                             "possessions": stints[poss]}))
    possessions = pd.concat(possessions).groupby(["player_id", "half"]).possessions.sum()
    counts = from_box.join(from_shots, how="outer").fillna(0.0).join(possessions, how="inner")
    rapm = {half: offense_rapm(stints[stints.half == half]) for half in ("A", "B")}
    rows = counts.reset_index()
    other = {"A": "B", "B": "A"}
    rows["target"] = [rapm[other[h]].get(p, np.nan) for p, h in zip(rows.player_id, rows.half)]
    other_poss = possessions.rename("other_possessions").reset_index()
    other_poss["half"] = other_poss.half.map(other)
    rows = rows.merge(other_poss, on=["player_id", "half"], how="left")
    enough = (rows.possessions >= MIN_POSSESSIONS) & (rows.other_possessions >= MIN_POSSESSIONS)
    rows = rows[enough].dropna(subset=["target"])
    for rate in RATES:
        rows[rate] = 100 * rows[rate] / rows.possessions
    rows["weight"] = np.minimum(rows.possessions, rows.other_possessions)
    rows["season"] = season
    for column in [*RATES, "target"]:
        rows[column] -= np.average(rows[column], weights=rows.weight)
    league_points_per_assisted_make = shots.assisted_points.sum() / shots.assisted_makes.sum()
    rows["points_per_assisted_make"] = league_points_per_assisted_make
    print(f"{season}: {len(rows)} player-halves, {league_points_per_assisted_make:.3f} points per assisted make",
          flush=True)
    return rows


def fit(rows: pd.DataFrame):
    model = sm.WLS(rows.target, sm.add_constant(rows[RATES]), weights=rows.weight)
    return model.fit(cov_type="cluster", cov_kwds={"groups": rows.player_id.to_numpy()})


def share(result, rows) -> float:
    per_make = np.average(rows.points_per_assisted_make, weights=rows.weight)
    x3, x4 = result.params["assists"], result.params["assisted_points"]
    return float(x3 / (x3 + x4 * per_make))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = pd.concat([season_rows(season) for season in SEASONS], ignore_index=True)
    rows.to_parquet("outputs/assist_credit_rows.parquet", index=False)
    pd.set_option("display.width", 200)
    for era, first, last in ERAS:
        part = rows[rows.season.between(first, last)]
        result = fit(part)
        seasons = sorted(part.season.unique())
        jack = np.array([share(fit(part[part.season != s]), part[part.season != s]) for s in seasons])
        jack_se = float(np.sqrt((len(jack) - 1) / len(jack) * ((jack - jack.mean()) ** 2).sum()))
        per_make = np.average(part.points_per_assisted_make, weights=part.weight)
        table = pd.DataFrame({"coefficient": result.params, "standard_error": result.bse, "z": result.tvalues})
        print(f"\n{era}: {len(part):,} player-halves, {part.player_id.nunique():,} players, R squared "
              f"{result.rsquared:.3f}; {per_make:.3f} points per assisted make")
        print(table.drop(index="const").round(4).to_string())
        print(f"assisted make, passer's share X3 / (X3 + X4 x {per_make:.2f}): {share(result, part):.3f}, "
              f"jackknife standard error over seasons {jack_se:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
