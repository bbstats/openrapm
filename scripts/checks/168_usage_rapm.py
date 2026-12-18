"""Usage RAPM, fast version: which of the five on offense used each play, 2027 regular season.

Each player gets one score.  On a play, the chance each of the five on the floor used it is exp(score)
over the five exp(score)s' total, so the fit only ever compares the five on the floor.
A play is a field-goal attempt or 0.44 of a free throw, the usage% convention.  Turnovers are left out:
the stint files keep them per team, not per player.  The stint files hold each lineup slot's attempts, and
counts per lineup are all this fit needs.
No box-score prior: log loss plus a small ridge toward 0, fitted by L-BFGS.
Within one season a whole team's scores can shift together without changing a single prediction; the
ridge settles that by putting each team's roster average near league average, and mid-season trades link teams.

Output columns
    raw_share     his plays over his team's plays while he is on the floor
    usage_avg     usage with four average teammates: w / (w + 4 * average w), w = exp(score),
                  the average weighted by plays on the floor, so the league's average player is 20%

    python scripts/checks/168_usage_rapm.py [season]
"""
import glob
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2027
FT_WEIGHT = 0.44
RIDGE = 2.0
MIN_PLAYS = 600

stints = pd.read_parquet(f"data/stints/{SEASON}_RS.parquet")
lineups, counts = [], []
for side in "ha":
    lineups.append(stints[[f"{side}{k}" for k in range(1, 6)]].to_numpy(np.int64))
    counts.append(np.stack([stints[f"fg2a_s{k}_{side}"] + stints[f"fg3a_s{k}_{side}"]
                            + FT_WEIGHT * stints[f"fta_s{k}_{side}"] for k in range(1, 6)], axis=1))
lineup = np.vstack(lineups)
used = np.vstack(counts).astype(float)
keep = used.sum(1) > 0
lineup, used = lineup[keep], used[keep]
ids, flat = np.unique(lineup.ravel(), return_inverse=True)
slot = flat.reshape(lineup.shape)
n_players, plays = len(ids), used.sum(1)


def loss_and_grad(score):
    s = score[slot]
    top = s.max(1, keepdims=True)
    e = np.exp(s - top)
    total = e.sum(1, keepdims=True)
    log_total = (top + np.log(total)).ravel()
    loss = (plays * log_total).sum() - (used * s).sum() + RIDGE * (score ** 2).sum()
    per_slot = plays[:, None] * (e / total) - used
    grad = np.bincount(slot.ravel(), weights=per_slot.ravel(), minlength=n_players) + 2 * RIDGE * score
    return loss, grad


fit = minimize(loss_and_grad, np.zeros(n_players), jac=True, method="L-BFGS-B",
               options={"maxiter": 5000, "gtol": 1e-7})
score = fit.x
on_floor = np.bincount(slot.ravel(), weights=np.repeat(plays, 5), minlength=n_players)
his = np.bincount(slot.ravel(), weights=used.ravel(), minlength=n_players)
weight = np.exp(score)
avg_weight = (on_floor * weight).sum() / on_floor.sum()

box = pd.concat([pd.read_parquet(f, columns=["gameId", "personId", "firstName", "familyName",
                                              "teamTricode", "fieldGoalsAttempted", "freeThrowsAttempted"])
                 for f in sorted(glob.glob(f"data/raw/box/{SEASON}/*.parquet"))])
names = box.groupby("personId").agg(name=("familyName", "last"), first=("firstName", "last"),
                                    team=("teamTricode", "last"), fga=("fieldGoalsAttempted", "sum"),
                                    fta=("freeThrowsAttempted", "sum"))
table = pd.DataFrame({"player_id": ids, "score": score, "plays_on_floor": on_floor, "his_plays": his,
                      "raw_share": his / on_floor, "usage_avg": weight / (weight + 4 * avg_weight)})
table = table.join(names, on="player_id")
table["player"] = table["first"].str[0] + ". " + table["name"]
table["box_plays"] = table["fga"] + FT_WEIGHT * table["fta"]

print(f"{SEASON}: {len(used):,} lineup rows, {plays.sum():,.0f} plays, {n_players} players; "
      f"converged {fit.success}, {fit.nit} iterations")
print(f"plays found in stints vs box score, all players: {his.sum() / table['box_plays'].sum():.3f}")
regular = table[table["plays_on_floor"] >= MIN_PLAYS].copy()
regular["change"] = regular["usage_avg"] - regular["raw_share"]
show = ["player", "team", "plays_on_floor", "raw_share", "usage_avg", "change"]
pd.set_option("display.width", 200)
fmt = {"raw_share": "{:.1%}".format, "usage_avg": "{:.1%}".format, "change": "{:+.1%}".format,
       "plays_on_floor": "{:,.0f}".format}
print(f"\nTop 25 by usage with four average teammates, {len(regular)} players with {MIN_PLAYS}+ plays on the floor")
print(regular.sort_values("usage_avg", ascending=False)[show].head(25).to_string(index=False, formatters=fmt))
print("\nBiggest rise over raw share")
print(regular.sort_values("change", ascending=False)[show].head(12).to_string(index=False, formatters=fmt))
print("\nBiggest drop from raw share")
print(regular.sort_values("change")[show].head(12).to_string(index=False, formatters=fmt))
table.sort_values("usage_avg", ascending=False).to_csv(f"outputs/usage_rapm_{SEASON}.csv", index=False)
