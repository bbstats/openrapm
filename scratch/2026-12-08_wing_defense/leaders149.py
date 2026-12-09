"""Read-only: experiment 149's full build, `product149`, against the published tables as they stood when the build
started (outputs/wing149/published_at_start/, copied there by product149.sh), after
scratch/2026-11-19_box_adj_reads/leaders143.py.  The registered readings of notes/DECISIONS.md, "Experiment 149", The
full build:

  1. the seasons before 2018, which have no matchup box scores: step 3 must be the published rows, and the final
     rating may move only where step 4 reads folds of 2018 on
  2. every season's top-rated player and WOSA leader in both tables
  3. how far regulars of 2018-2026 move, and the product's move on defense beside the test build's (wing149 less rd143)
  4. players under 100 defensive possessions who move 0.5 or more on defense, 2018-2027
  5. the 2025-26 and 2026-27 top 20 of either table, and 2026-27's largest moves on defense

Writes outputs/csv/leaders149_product.csv (one row a season) and outputs/csv/moves149_product.csv (every player-season
in both tables).
    .venv/Scripts/python scratch/2026-12-08_wing_defense/leaders149.py [--new product149]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
START = OUT / "wing149" / "published_at_start"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)
KEYS = ["season", "player_id"]
VALUES = ["rating_off", "rating_def", "rating_total", "wosa", "box_adj_def", "box_adj_off"]
SPANS = (("1997-2013", 1997, 2013), ("2014-2017", 2014, 2017), ("2018-2026", 2018, 2026), ("2027", 2027, 2027))
REGULAR, SMALL, BIG_MOVE, LISTED = 1000, 100, 0.5, 250


def label_of(season: int) -> str:
    return f"{season - 1}-{str(season)[2:]}"


def paired(today: pd.DataFrame, new: pd.DataFrame, values) -> pd.DataFrame:
    keep = KEYS + ["player_name", "poss_off", "poss_def"] + list(values)
    both = today[keep].merge(new[KEYS + list(values)], on=KEYS, suffixes=("_today", "_new"), how="outer",
                             indicator=True)
    only = both[both._merge != "both"]
    print(f"player-seasons: {len(today):,} published, {len(new):,} new, {len(only)} in one table alone")
    return both[both._merge == "both"].drop(columns="_merge").reset_index(drop=True)


def spans(both: pd.DataFrame, values, title: str) -> None:
    rows = []
    for name, first, last in SPANS:
        part = both[both.season.between(first, last)]
        record = {"seasons": name, "player-seasons": len(part)}
        for value in values:
            gap = (part[f"{value}_new"] - part[f"{value}_today"]).abs()
            record[f"{value} median"] = gap.median()
            record[f"{value} largest"] = gap.max()
        rows.append(record)
    print(f"\n=== {title} ===")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}" if v < 1e-3 else f"{v:.3f}"))


def by_season(both: pd.DataFrame) -> None:
    rows = []
    for season in range(2012, 2028):
        part = both[both.season == season]
        gap = (part.rating_total_new - part.rating_total_today).abs()
        rows.append({"season": label_of(season), "players": len(part), "median": gap.median(),
                     "largest": gap.max(), "wosa largest": (part.wosa_new - part.wosa_today).abs().max()})
    print("\n=== the final rating's move by season, every player, 2011-12 on ===")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2e}" if v < 1e-3 else f"{v:.3f}"))


def leaders(both: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, group in both.groupby("season"):
        record = {"season": label_of(int(season))}
        for what in ("rating_total", "wosa"):
            for side in ("today", "new"):
                top = group.loc[group[f"{what}_{side}"].idxmax()]
                record[f"{what} leader {side}"] = top.player_name
                record[f"{what} {side}"] = round(float(top[f"{what}_{side}"]), 2)
        rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "csv" / "leaders149_product.csv", index=False)
    for what, words in (("rating_total", "top-rated player"), ("wosa", "WOSA leader")):
        print(f"\n=== every season's {words}: published, then the new build ===")
        print(table[["season", f"{what} leader today", f"{what} today", f"{what} leader new", f"{what} new"]]
              .to_string(index=False))
        changed = table[table[f"{what} leader today"] != table[f"{what} leader new"]]
        print(f"seasons whose {words} changes: {len(changed)}")
        for _, row in changed.iterrows():
            season = int(row.season[:4]) + 1
            group = both[both.season == season].set_index("player_name")
            for name in (row[f"{what} leader today"], row[f"{what} leader new"]):
                print(f"    {row.season} {name}: {group.loc[name, f'{what}_today']:.3f} to "
                      f"{group.loc[name, f'{what}_new']:.3f}")
    return table


def regulars(both: pd.DataFrame) -> None:
    part = both[(both.poss_off >= REGULAR) & both.season.between(2018, 2026)].copy()
    rows = []
    for value in ("rating_def", "rating_off", "rating_total", "wosa"):
        gap = (part[f"{value}_new"] - part[f"{value}_today"]).abs()
        rows.append({"value": value, "median": gap.median(), "ninetieth percentile": gap.quantile(0.9),
                     "largest": gap.max(), "0.5 or more": int((gap >= BIG_MOVE).sum())})
    print(f"\n=== regulars of {REGULAR:,} or more offensive possessions, 2018-2026: {len(part):,} player-seasons ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    part["move"] = part.rating_total_new - part.rating_total_today
    part["move_def"] = part.rating_def_new - part.rating_def_today
    shown = part.reindex(part.move.abs().sort_values(ascending=False).index).head(12)
    shown = shown.assign(season=shown.season.map(label_of))
    print("\nthe twelve largest moves of the total among them")
    print(shown[["season", "player_name", "rating_total_today", "rating_total_new", "move", "move_def", "wosa_today",
                 "wosa_new", "poss_off"]].round(2).to_string(index=False))
    # the product's move on defense beside the test build's
    test = pd.read_parquet(OUT / "season_ratings_wing149.parquet")[KEYS + ["rating_def"]].merge(
        pd.read_parquet(OUT / "season_ratings_rd143.parquet")[KEYS + ["rating_def"]], on=KEYS,
        suffixes=("_test", "_test_today"))
    joined = part.merge(test, on=KEYS)
    joined["test_move"] = joined.rating_def_test - joined.rating_def_test_today
    gap = (joined.move_def - joined.test_move).abs()
    print(f"\nthe move on defense in this build beside the test build's, {len(joined):,} regulars: correlation "
          f"{np.corrcoef(joined.move_def, joined.test_move)[0, 1]:.3f}; standard deviation {joined.move_def.std():.3f} "
          f"here and {joined.test_move.std():.3f} in the test build; the two differ by a median "
          f"{gap.median():.3f}, largest {gap.max():.3f}")


def small_players(both: pd.DataFrame) -> None:
    part = both[(both.poss_def < SMALL) & (both.season >= 2018)].copy()
    part["move_def"] = part.rating_def_new - part.rating_def_today
    moved = part[part.move_def.abs() >= BIG_MOVE]
    print(f"\n=== players under {SMALL} defensive possessions, 2018-2027: {len(part):,}; {len(moved)} move "
          f"{BIG_MOVE} or more on defense; the largest move {part.move_def.abs().max():.3f} ===")
    shown = part.reindex(part.move_def.abs().sort_values(ascending=False).index).head(6)
    shown = shown.assign(season=shown.season.map(label_of))
    print(shown[["season", "player_name", "poss_def", "rating_def_today", "rating_def_new", "move_def"]].round(2)
          .to_string(index=False))
    middle = both[(both.poss_def >= SMALL) & (both.poss_def < REGULAR) & (both.season >= 2018)].copy()
    middle["move_def"] = middle.rating_def_new - middle.rating_def_today
    print(f"players of {SMALL} to {REGULAR - 1} defensive possessions, 2018-2027: {len(middle):,}; "
          f"{int((middle.move_def.abs() >= BIG_MOVE).sum())} move {BIG_MOVE} or more on defense")
    shown = middle.reindex(middle.move_def.abs().sort_values(ascending=False).index).head(6)
    shown = shown.assign(season=shown.season.map(label_of))
    print(shown[["season", "player_name", "poss_def", "rating_def_today", "rating_def_new", "move_def"]].round(2)
          .to_string(index=False))


def top20(both: pd.DataFrame, season: int, least: int) -> None:
    group = both[(both.season == season) & (both.poss_off >= least)].copy()
    group["rank today"] = group.rating_total_today.rank(ascending=False).astype(int)
    group["rank new"] = group.rating_total_new.rank(ascending=False).astype(int)
    group["change"] = group.rating_total_new - group.rating_total_today
    group["change_def"] = group.rating_def_new - group.rating_def_today
    top = group[(group["rank today"] <= 20) | (group["rank new"] <= 20)].sort_values("rank new")
    print(f"\n=== {label_of(season)} top 20 of either table, {least} or more offensive possessions: "
          f"{len(group)} players ===")
    print(top[["player_name", "rating_off_today", "rating_def_today", "rating_total_today", "rating_off_new",
               "rating_def_new", "rating_total_new", "change", "rank today", "rank new", "wosa_today", "wosa_new",
               "poss_off"]].round(2).to_string(index=False))
    print(f"in today's top 20 and not the new one: "
          f"{sorted(top[(top['rank today'] <= 20) & (top['rank new'] > 20)].player_name)}; in the new one and not "
          f"today's: {sorted(top[(top['rank new'] <= 20) & (top['rank today'] > 20)].player_name)}; "
          f"moving {BIG_MOVE} or more: {sorted(top[top.change.abs() >= BIG_MOVE].player_name)}")
    for words, ascending in (("up", False), ("down", True)):
        shown = group.sort_values("change_def", ascending=ascending).head(6)
        print(f"{label_of(season)} largest moves on defense, {words}")
        print(shown[["player_name", "rating_def_today", "rating_def_new", "change_def", "box_adj_def_today",
                     "box_adj_def_new", "rating_total_today", "rating_total_new", "poss_off"]].round(2)
              .to_string(index=False))
    wosa = group.sort_values("wosa_new", ascending=False).head(8)
    print(f"{label_of(season)} WOSA, the first eight of the new build")
    print(wosa[["player_name", "wosa_today", "wosa_new", "rating_total_today", "rating_total_new"]].round(2)
          .to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--new", default="product149")
    args = parser.parse_args()
    for suffix, values in (("_step3", ["rating_off", "rating_def"]), ("_step4", ["rating_off", "rating_def"])):
        print(f"\n--- season_ratings_{args.new}{suffix} against the published one ---")
        both = paired(pd.read_parquet(START / f"season_ratings_product{suffix}.parquet"),
                      pd.read_parquet(OUT / f"season_ratings_{args.new}{suffix}.parquet"), values)
        spans(both, values, f"how far a rating moves at {suffix[1:]}, every player")
    print(f"\n--- season_ratings_{args.new}, the final table, against the published one ---")
    both = paired(pd.read_parquet(START / "season_ratings_product.parquet"),
                  pd.read_parquet(OUT / f"season_ratings_{args.new}.parquet"), VALUES)
    both.to_csv(OUT / "csv" / "moves149_product.csv", index=False)
    spans(both, ["rating_off", "rating_def", "rating_total", "wosa"], "how far the final rating and WOSA move")
    by_season(both)
    leaders(both)
    regulars(both)
    small_players(both)
    top20(both, 2026, 0)
    top20(both, 2027, LISTED)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
