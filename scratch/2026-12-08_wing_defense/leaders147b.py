"""Read-only: the rebuild's product build, `product147b`, against the published tables, `product`, after
scratch/2026-11-19_box_adj_reads/leaders143.py.  Two versions of the new table are read:

- as built: every season from `product147b`;
- as it would be published: today's rows for the seasons before 2018 (the owner, 2026-12-08: "Both inputs, pre-2018
  untouched") and `product147b`'s rows from 2018 on.

Printed: how far regulars move as built, by group of seasons (1997-2013, where step 4 reads no fold season with the two
inputs; 2014-2017, where it does; 2018-2026; 2027); every season's top-rated player and WOSA leader in both tables, as
built and as it would be published; the 2026 and 2027 top 20 by rating with who moved; the largest defense moves of
2026.

Writes outputs/csv/leaders<out>.csv (one row a season, as it would be published) and outputs/csv/moves<out>.csv
(every player-season in both tables, as built).
    .venv/Scripts/python scratch/2026-12-08_wing_defense/leaders147b.py [--new product147b] [--today product]
"""
import argparse
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 240)
KEEP = ["season", "player_id", "player_name", "rating_off", "rating_def", "rating_total", "poss_off", "poss_def",
        "wosa"]
FIRST_WITH_INPUTS = 2018
GROUPS = (("1997-2013", 1997, 2013), ("2014-2017", 2014, 2017), ("2018-2026", 2018, 2026), ("2027", 2027, 2027))


def leaders(both: pd.DataFrame) -> pd.DataFrame:
    """One row a season: the top-rated player and the WOSA leader in each table, with their numbers."""
    rows = []
    for season, group in both.groupby("season"):
        record = {"season": season}
        for what in ("rating_total", "wosa"):
            for side in ("today", "new"):
                top = group.loc[group[f"{what}_{side}"].idxmax()]
                record[f"{what} leader {side}"] = top.player_name
                record[f"{what} {side}"] = round(float(top[f"{what}_{side}"]), 2)
        rows.append(record)
    return pd.DataFrame(rows)


def say_changes(table: pd.DataFrame, both: pd.DataFrame, label: str) -> None:
    for what in ("rating_total", "wosa"):
        changed = table[table[f"{what} leader today"] != table[f"{what} leader new"]]
        print(f"\n{label}: seasons whose {what} leader changes: {len(changed)} of {len(table)}")
        if len(changed):
            print(changed[["season", f"{what} leader today", f"{what} today", f"{what} leader new", f"{what} new"]]
                  .to_string(index=False))
            for _, row in changed.iterrows():
                group = both[both.season == row.season].set_index("player_name")
                for name in (row[f"{what} leader today"], row[f"{what} leader new"]):
                    print(f"    {row.season} {name}: {group.loc[name, f'{what}_today']:.2f} to "
                          f"{group.loc[name, f'{what}_new']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--new", default="product147b")
    parser.add_argument("--today", default="product")
    parser.add_argument("--out", default="147b_product")
    args = parser.parse_args()
    today = pd.read_parquet(f"outputs/season_ratings_{args.today}.parquet")[KEEP]
    new = pd.read_parquet(f"outputs/season_ratings_{args.new}.parquet")[KEEP]
    keys = ["season", "player_id"]
    both = today.merge(new.drop(columns=["player_name", "poss_off", "poss_def"]), on=keys,
                       suffixes=("_today", "_new"), how="outer", indicator=True)
    print(f"player-seasons: {len(today)} today, {len(new)} new, {int((both._merge == 'both').sum())} in both")
    for side, word in (("left_only", "today only"), ("right_only", "new only")):
        alone = both[both._merge == side]
        if len(alone):
            print(f"  {word}: {len(alone)}, by season {alone.season.value_counts().sort_index().to_dict()}")
    both = both[both._merge == "both"].drop(columns="_merge")
    both.to_csv(f"outputs/csv/moves{args.out}.csv", index=False)

    print("\nas built, how far regulars of 1,000 or more defensive possessions move, points per 100")
    regulars = both[both.poss_def >= 1000]
    rows = []
    for label, first, last in GROUPS:
        part = regulars[regulars.season.between(first, last)]
        record = {"seasons": label, "regulars": len(part)}
        for side, column in (("offense", "rating_off"), ("defense", "rating_def"), ("total", "rating_total")):
            move = (part[f"{column}_new"] - part[f"{column}_today"]).abs()
            record[f"{side} median"] = move.median()
            record[f"{side} largest"] = move.max()
            record[f"{side} 0.1 or more"] = int((move >= 0.1).sum())
        rows.append(record)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    early = regulars[regulars.season < FIRST_WITH_INPUTS]
    early = early.assign(move=early.rating_def_new - early.rating_def_today)
    print("\nas built, the largest defense moves before 2018")
    print(early.reindex(early.move.abs().sort_values(ascending=False).index).head(10)
          [["season", "player_name", "rating_def_today", "rating_def_new", "move"]].round(3).to_string(index=False))
    by_season = early.groupby("season").move.agg(lambda move: move.abs().max())
    print("  by season, the largest: " + ", ".join(f"{season} {value:.3f}" for season, value in by_season.items()))

    say_changes(leaders(both), both, "as built")
    published = both.copy()
    before = published.season < FIRST_WITH_INPUTS
    for column in ("rating_off", "rating_def", "rating_total", "wosa"):
        published.loc[before, f"{column}_new"] = published.loc[before, f"{column}_today"]
    table = leaders(published)
    table.to_csv(f"outputs/csv/leaders{args.out}.csv", index=False)
    say_changes(table, published, "as it would be published, the seasons before 2018 left as they are")

    for season in (2026, 2027):
        group = both[both.season == season].copy()
        group["rank today"] = group.rating_total_today.rank(ascending=False).astype(int)
        group["rank new"] = group.rating_total_new.rank(ascending=False).astype(int)
        group["change"] = group.rating_total_new - group.rating_total_today
        group["defense change"] = group.rating_def_new - group.rating_def_today
        top = group[(group["rank today"] <= 20) | (group["rank new"] <= 20)].sort_values("rank new")
        print(f"\n{season} top 20, either table")
        print(top[["player_name", "rating_off_new", "rating_def_new", "rating_total_today", "rating_total_new",
                   "change", "defense change", "rank today", "rank new", "wosa_today", "wosa_new"]]
              .round(2).to_string(index=False))
        played = group[group.poss_def >= (1000 if season == 2026 else 300)]
        ordered = played.sort_values("defense change")
        columns = ["player_name", "rating_def_today", "rating_def_new", "defense change"]
        print(f"\n{season} defense, the ten largest rises and the ten largest falls")
        print(ordered.tail(10).iloc[::-1][columns].round(2).to_string(index=False))
        print(ordered.head(10)[columns].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
