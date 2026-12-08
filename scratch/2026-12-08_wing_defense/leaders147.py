"""Read-only: experiment 147's test build, `wing147`, against the incumbent's, `rd143`: every season's top-rated
player in both, how far regulars moved by era, the 2026 top 20 by rating in either table, and 2026's largest moves on
defense with each mover's two inputs beside them (after scratch/2026-11-19_box_adj_reads/leaders143.py; the test
build's tables carry no WOSA, which the product build's do).

Writes outputs/csv/leaders147.csv (one row a season) and outputs/csv/moves147.csv (every player-season in both).
    .venv/Scripts/python scratch/2026-12-08_wing_defense/leaders147.py [--new wing147] [--today rd143]
"""
import argparse
import sys

import pandas as pd

from openrapm import second_prior
from openrapm.commands.build import season_lineup_rows
from openrapm.data.config import load_config
from openrapm.data.matchups import matchup_defence_inputs

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 240)
pd.set_option("display.max_rows", 200)
KEEP = ["season", "player_id", "player_name", "rating_off", "rating_def", "rating_total", "poss_off", "poss_def"]
GUARDED, TURNOVERS = second_prior.MATCHUP_DEFENCE


def season_inputs(season: int) -> pd.DataFrame:
    """player_id -> the two inputs from all of the season's games, as the full rating reads them."""
    cfg = load_config()
    panel = pd.read_parquet("outputs/season_panel.parquet")
    offence = panel[(panel.side == "O") & (panel.season == season) & (panel.possessions > 0)]
    return matchup_defence_inputs(cfg, season, season_lineup_rows(cfg, season), offence)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--new", default="wing147")
    parser.add_argument("--today", default="rd143")
    parser.add_argument("--out", default="147", help="the suffix of the three files written to outputs/csv")
    args = parser.parse_args()
    today = pd.read_parquet(f"outputs/season_ratings_{args.today}.parquet")[KEEP]
    new = pd.read_parquet(f"outputs/season_ratings_{args.new}.parquet")[KEEP]
    both = today.merge(new.drop(columns=["player_name", "poss_off", "poss_def"]), on=["season", "player_id"],
                       suffixes=("_today", "_new"))
    print(f"{len(today):,} player-seasons today, {len(new):,} new, {len(both):,} in both")
    for side in ("off", "def", "total"):
        both[f"change_{side}"] = both[f"rating_{side}_new"] - both[f"rating_{side}_today"]
    both.to_csv(f"outputs/csv/moves{args.out}.csv", index=False)
    rows = []
    for season, group in both.groupby("season"):
        record = {"season": season}
        for side in ("today", "new"):
            top = group.loc[group[f"rating_total_{side}"].idxmax()]
            record[f"leader {side}"] = top.player_name
            record[f"rating {side}"] = round(float(top[f"rating_total_{side}"]), 2)
        rows.append(record)
    leaders = pd.DataFrame(rows)
    leaders.to_csv(f"outputs/csv/leaders{args.out}.csv", index=False)
    changed = leaders[leaders["leader today"] != leaders["leader new"]]
    print(f"\nseasons whose top-rated player changes: {len(changed)} of {len(leaders)}")
    if len(changed):
        print(changed.to_string(index=False))
        for _, row in changed.iterrows():
            group = both[both.season == row.season].set_index("player_name")
            for name in (row["leader today"], row["leader new"]):
                print(f"    {row.season} {name}: {group.loc[name, 'rating_total_today']:.2f} to "
                      f"{group.loc[name, 'rating_total_new']:.2f}")
    regulars = both[both.poss_off >= 1000]
    print("\nregulars of 1,000 or more offensive possessions: how far a rating moves, points per 100")
    table = []
    for label, part in (("1997-2017", regulars[regulars.season <= 2017]), ("2018-2026", regulars[regulars.season >= 2018])):
        for side, name in (("off", "offense"), ("def", "defense"), ("total", "total")):
            move = part[f"change_{side}"].abs()
            table.append({"seasons": label, "rating": name, "players": len(part), "median": move.median(),
                          "ninetieth percentile": move.quantile(0.9), "largest": move.max(),
                          "moved 0.1 or more": int((move >= 0.1).sum())})
    print(pd.DataFrame(table).round(3).to_string(index=False))
    group = both[both.season == 2026].copy()
    group["rank today"] = group.rating_total_today.rank(ascending=False).astype(int)
    group["rank new"] = group.rating_total_new.rank(ascending=False).astype(int)
    top = group[(group["rank today"] <= 20) | (group["rank new"] <= 20)].sort_values("rank new")
    print("\n2026 top 20, either table")
    print(top[["player_name", "rating_off_today", "rating_off_new", "rating_def_today", "rating_def_new",
               "rating_total_today", "rating_total_new", "change_total", "rank today", "rank new"]]
          .round(2).to_string(index=False))
    inputs = season_inputs(2026)
    group = group.merge(inputs, left_on="player_id", right_index=True, how="left")
    group["def rank today"] = group.rating_def_today.rank(ascending=False).astype(int)
    group["def rank new"] = group.rating_def_new.rank(ascending=False).astype(int)
    played = group[group.poss_def >= 1000]
    shown = ["player_name", "rating_def_today", "rating_def_new", "change_def", GUARDED, TURNOVERS, "poss_def",
             "def rank today", "def rank new"]
    print(f"\n2026, regulars of 1,000 or more defensive possessions ({len(played)}): the 15 whose defense rating rises "
          f"most")
    print(played.sort_values("change_def", ascending=False).head(15)[shown].round(2).to_string(index=False))
    print("\n2026, the 15 whose defense rating falls most")
    print(played.sort_values("change_def").head(15)[shown].round(2).to_string(index=False))
    print("\n2026 regulars: the change on defense against the two inputs")
    print(played[["change_def", GUARDED, TURNOVERS]].corr().round(3).to_string())
    played.sort_values("change_def", ascending=False)[shown].to_csv(
        f"outputs/csv/defense_moves{args.out}_2026.csv", index=False)


if __name__ == "__main__":
    main()
