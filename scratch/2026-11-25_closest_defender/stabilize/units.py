"""Step 2 of "Do the looks make shot stats settle faster?": each unit's first n games and the games it is scored on.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/stabilize/units.py [season ...]

Reads out/prices_<season>.parquet (prices.py).  Five units, each with twos and threes apart:
    shooter     a shooter's own attempts
    team_off    a team's own attempts
    team_def    a team's opponents' attempts
    floor_def   a player on the floor: the opponents' attempts
    floor_off   a player on the floor: his teammates' attempts, not his own

A team's games are its 82 in date order; a player's are the games he took the floor in (the floor table), in date
order.  For each unit and n, the sums over its first n games: attempts A, makes M, and the expected makes under each
price E_<price>; and the sums over the games it is scored on: attempts B, makes Y, and V = the sum of p(1 - p) under
the fullest price (the coin-flip noise of the target).  Two targets:
    rest    every game after the first n (n = 5, 10, 20, 40)
    fixed   every game after game 60 for a team, after his own game 40 for a player, the same for every n up to
            that cut (n = 5, 10, ..., cut): the raw rate's curve for "games saved" is read on this fixed target

Eligibility, fixed here before any score: at least 20 games left after the cut for every unit; for a player at least
100 attempts of that value left in the target for his own shots, and at least 300 for the two on-the-floor stats.

Writes out/units_<season>.parquet.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = HERE / "out"
SEASONS = [2014, 2015, 2016, 2017, 2019, 2024, 2025, 2026]
PRICES = ["loc", "rng", "full", "rng_prior", "rng_placebo", "full_prior", "full_dtplacebo"]
REST_N = [5, 10, 20, 40]
CUT = {"team": 60, "player": 40}
MIN_LEFT_GAMES = 20
MIN_LEFT_ATTEMPTS = {"shooter": 100, "floor_def": 300, "floor_off": 300, "team_off": 0, "team_def": 0}
KIND = {"shooter": "player", "floor_def": "player", "floor_off": "player", "team_off": "team", "team_def": "team"}


def say(msg):
    print(f"{time.strftime('%I:%M:%S %p')}  {msg}", flush=True)


def game_lists(season: int, shots: pd.DataFrame):
    """(team games, player games): unit, game_id, g (1, 2, ... in date order), cluster (team-season)."""
    dates = shots.drop_duplicates("game_id").set_index("game_id").date
    fl = pd.read_parquet(BASE / "shared" / f"floor_{season}_RS.parquet",
                         columns=["game_id", "home_id", "away_id"] + [f"h{i}" for i in range(1, 6)] +
                         [f"a{i}" for i in range(1, 6)])
    fl = fl[fl.game_id.isin(dates.index)]
    games = fl.drop_duplicates("game_id")
    team = pd.concat([games[["game_id", "home_id"]].rename(columns={"home_id": "unit"}),
                      games[["game_id", "away_id"]].rename(columns={"away_id": "unit"})])
    team["cluster"] = team.unit
    parts = []
    for side, tcol in (("h", "home_id"), ("a", "away_id")):
        for i in range(1, 6):
            parts.append(fl[["game_id", f"{side}{i}", tcol]].rename(columns={f"{side}{i}": "unit", tcol: "team"}))
    player = pd.concat(parts).drop_duplicates(["game_id", "unit"])
    player = player[player.unit > 0]
    out = []
    for t in (team, player):
        t = t.assign(date=t.game_id.map(dates)).sort_values(["unit", "date", "game_id"]).reset_index(drop=True)
        t["g"] = t.groupby("unit").cumcount() + 1
        if "team" in t:                  # a player's team-season for clustering: his team in his first game
            first = t[t.g == 1].set_index("unit").team
            t["cluster"] = t.unit.map(first)
            t = t.drop(columns="team")
        out.append(t[["unit", "game_id", "g", "cluster"]])
    return out


def per_unit_game(shots: pd.DataFrame) -> dict:
    """Sums per unit, game and value for each stat."""
    s = shots.copy()
    s["A"] = 1.0
    s["M"] = s.made.astype(float)
    for p in PRICES:
        s[f"E_{p}"] = s[f"p_{p}"]
    s["V"] = s.p_full * (1 - s.p_full)
    cols = ["A", "M"] + [f"E_{p}" for p in PRICES] + ["V"]
    keep = ["game_id", "value"] + cols
    out = {
        "shooter": s[keep + ["shooter"]].rename(columns={"shooter": "unit"}),
        "team_off": s[keep + ["team"]].rename(columns={"team": "unit"}),
        "team_def": s[keep + ["opp"]].rename(columns={"opp": "unit"}),
        "floor_def": pd.concat([s[keep + [f"d{i}"]].rename(columns={f"d{i}": "unit"}) for i in range(1, 6)]),
        "floor_off": pd.concat([s.loc[s[f"o{i}"] != s.shooter, keep + [f"o{i}"]].rename(columns={f"o{i}": "unit"})
                                for i in range(1, 6)]),
    }
    return {k: v[v.unit > 0].groupby(["unit", "game_id", "value"], as_index=False)[cols].sum()
            for k, v in out.items()}, cols


def build(season: int) -> pd.DataFrame:
    shots = pd.read_parquet(OUT / f"prices_{season}.parquet")
    teams, players = game_lists(season, shots)
    sums, cols = per_unit_game(shots)
    rows = []
    for stat, agg in sums.items():
        kind = KIND[stat]
        base = teams if kind == "team" else players
        grid = pd.concat([base.assign(value=v) for v in (2, 3)], ignore_index=True)
        grid = grid.merge(agg, on=["unit", "game_id", "value"], how="left").fillna({c: 0.0 for c in cols})
        missing = len(agg) - len(agg.merge(base[["unit", "game_id"]], on=["unit", "game_id"]))
        if missing:
            say(f"  {season} {stat}: {missing} unit-games with shots but not in the game list (dropped)")
        grid = grid.sort_values(["unit", "value", "g"]).reset_index(drop=True)
        cum = grid.groupby(["unit", "value"])[cols].cumsum()
        cum.columns = [f"c_{c}" for c in cols]
        grid = pd.concat([grid, cum], axis=1)
        G = grid.groupby(["unit", "value"]).g.transform("max")
        grid["G"] = G
        total = grid[grid.g == grid.G].set_index(["unit", "value"])[[f"c_{c}" for c in cols]]

        def at(n):
            t = grid[grid.g == n].set_index(["unit", "value"])
            return t[[f"c_{c}" for c in cols] + ["G", "cluster"]]

        targets = []
        for n in REST_N:
            first = at(n)
            rest = total.reindex(first.index) - first[[f"c_{c}" for c in cols]]
            targets.append(("rest", n, n, first, rest))
        cut = CUT[kind]
        at_cut = at(cut)
        after = total.reindex(at_cut.index) - at_cut[[f"c_{c}" for c in cols]]
        for n in range(5, cut + 1, 5):
            first = at(n).reindex(at_cut.index).dropna(subset=["G"])
            targets.append(("fixed", n, cut, first, after.reindex(first.index)))
        for mode, n, start, first, target in targets:
            t = pd.DataFrame({
                "season": season, "stat": stat, "mode": mode, "n": n,
                "left_games": first.G.to_numpy() - start, "cluster": first.cluster.to_numpy(),
                "A": first.c_A.to_numpy(), "M": first.c_M.to_numpy(),
                **{f"E_{p}": first[f"c_E_{p}"].to_numpy() for p in PRICES},
                "B": target.c_A.to_numpy(), "Y": target.c_M.to_numpy(), "V": target.c_V.to_numpy(),
            }, index=first.index).reset_index()
            t = t[(t.left_games >= MIN_LEFT_GAMES) & (t.B >= max(MIN_LEFT_ATTEMPTS[stat], 1))]
            rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    league = shots.groupby("value").made.mean()
    out["L"] = out.value.map(league)
    return out


def main():
    seasons = [int(a) for a in sys.argv[1:]] or SEASONS
    for season in seasons:
        path = OUT / f"units_{season}.parquet"
        if path.exists():
            say(f"{season}: already written")
            continue
        if not (OUT / f"prices_{season}.parquet").exists():
            say(f"{season}: no prices yet")
            continue
        t0 = time.time()
        out = build(season)
        out.to_parquet(path, index=False)
        n = out[out["mode"] == "rest"].groupby(["stat", "value", "n"]).size().unstack("n")
        say(f"{season}: {len(out)} rows [{time.time() - t0:.0f}s]; units scored on the rest of the season:\n{n}")


if __name__ == "__main__":
    main()
