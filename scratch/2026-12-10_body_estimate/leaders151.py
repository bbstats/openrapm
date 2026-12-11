"""Read-only: experiment 151's eye check, as experiment 150's and who moves (notes/DECISIONS.md, "Experiment 150", readings 4 and 5), after
scratch/2026-12-08_wing_defense/leaders149.py.

1. The two test builds, wing149 and oncourt150: every season's top-rated player, and the 2026 top 20 of either.
2. 2026-27 so far: today150_2027 against the published rows, which it must equal, then beside oncourt150_2027: the top
   20 of 250 or more offensive possessions and the WOSA leader.
3. Who moves, points per 100 at the shipped stage, regulars of 1,000 or more possessions on that end: by listed height
   band and era, and by name the five tallest, shortest, heaviest and lightest regulars of 2026.

Writes outputs/csv/leaders_<new>.csv (one row a season) and outputs/csv/moves_<new>.csv (every player-season of both).
    .venv/Scripts/python scratch/2026-12-10_no_body/leaders150.py [--today wing149] [--new oncourt150]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)
KEYS = ["season", "player_id"]
VALUES = ["rating_off", "rating_def", "rating_total", "box_adj_off", "box_adj_def"]
REGULAR, LISTED = 1000, 250
BANDS = ((0, 74, "6'2\" or shorter"), (75, 78, "6'3\" to 6'6\""), (79, 81, "6'7\" to 6'9\""),
         (82, 99, "6'10\" or taller"))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))


def label_of(season: int) -> str:
    return f"{season - 1}-{str(season)[2:]}"


def feet(inches: float) -> str:
    return f"{int(inches) // 12}'{int(inches) % 12}\""


def paired(today: pd.DataFrame, new: pd.DataFrame, values) -> pd.DataFrame:
    keep = KEYS + ["player_name", "poss_off", "poss_def"] + list(values)
    both = today[keep].merge(new[KEYS + list(values)], on=KEYS, suffixes=("_today", "_new"), how="outer",
                             indicator=True)
    print(f"player-seasons: {len(today):,} today, {len(new):,} new, {int((both._merge != 'both').sum())} in one alone")
    both = both[both._merge == "both"].drop(columns="_merge").reset_index(drop=True)
    for end in ("off", "def", "total"):
        both[f"move_{end}"] = both[f"rating_{end}_new"] - both[f"rating_{end}_today"]
    return both


NAMES = {"new": "oncourt150"}       # the build beside today's, for the output files' names


def leaders(both: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, group in both.groupby("season"):
        record = {"season": label_of(int(season))}
        for side in ("today", "new"):
            top = group.loc[group[f"rating_total_{side}"].idxmax()]
            record[f"leader {side}"] = top.player_name
            record[f"rating {side}"] = round(float(top[f"rating_total_{side}"]), 2)
        rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "csv" / f"leaders_{NAMES['new']}.csv", index=False)
    print("\n=== every season's top-rated player, the two test builds ===")
    print(table.to_string(index=False))
    changed = table[table["leader today"] != table["leader new"]]
    print(f"seasons whose top-rated player changes: {len(changed)}")
    for _, row in changed.iterrows():
        group = both[both.season == int(row.season[:4]) + 1].set_index("player_name")
        for name in (row["leader today"], row["leader new"]):
            print(f"    {row.season} {name}: {group.loc[name, 'rating_total_today']:.2f} to "
                  f"{group.loc[name, 'rating_total_new']:.2f}")
    return table


def top20(both: pd.DataFrame, season: int, least: int, wosa: bool = False) -> None:
    group = both[(both.season == season) & (both.poss_off >= least)].copy()
    group["rank today"] = group.rating_total_today.rank(ascending=False).astype(int)
    group["rank new"] = group.rating_total_new.rank(ascending=False).astype(int)
    top = group[(group["rank today"] <= 20) | (group["rank new"] <= 20)].sort_values("rank new")
    shown = ["player_name", "rating_off_today", "rating_def_today", "rating_total_today", "rating_off_new",
             "rating_def_new", "rating_total_new", "move_total", "rank today", "rank new", "poss_off"]
    if wosa:
        shown[-1:-1] = ["wosa_today", "wosa_new"]
    print(f"\n=== {label_of(season)} top 20 of either table, {least} or more offensive possessions: "
          f"{len(group)} players ===")
    print(top[shown].round(2).to_string(index=False))
    print(f"in today's top 20 and not the new one: "
          f"{sorted(top[(top['rank today'] <= 20) & (top['rank new'] > 20)].player_name)}; in the new one and not "
          f"today's: {sorted(top[(top['rank new'] <= 20) & (top['rank today'] > 20)].player_name)}")
    if wosa:
        for side in ("today", "new"):
            first = group.loc[group[f"wosa_{side}"].idxmax()]
            print(f"WOSA leader {side}: {first.player_name}, {first[f'wosa_{side}']:.2f}")


def bands(both: pd.DataFrame, panel: pd.DataFrame) -> None:
    joined = both.merge(panel, on=KEYS, how="left")
    rows = []
    for end, poss in (("off", "poss_off"), ("def", "poss_def")):
        regulars = joined[joined[poss] >= REGULAR]
        for low, high, words in BANDS:
            inside = regulars[regulars.height_in.between(low, high)]
            for era, first, last in ERAS:
                part = inside[inside.season.between(first, last)][f"move_{end}"]
                rows.append({"end": "offense" if end == "off" else "defense", "listed height": words, "era": era,
                             "player-seasons": len(part), "mean move": part.mean(), "median move": part.median(),
                             "largest down": part.min(), "largest up": part.max()})
    table = pd.DataFrame(rows)
    print(f"\n=== who moves by listed height, regulars of {REGULAR:,} or more possessions on that end; points per "
          f"100 at the shipped stage, new less today; on defense above 0 is better defense ===")
    print(table.round(3).to_string(index=False))
    missing = int(joined.height_in.isna().sum())
    print(f"player-seasons without a listed height: {missing}")


def named(both: pd.DataFrame, panel: pd.DataFrame, season: int) -> None:
    group = both[(both.season == season) & (both.poss_off >= REGULAR)].merge(panel, on=KEYS, how="left")
    group["listed"] = group.height_in.map(lambda v: feet(v) if pd.notna(v) else "")
    columns = ["player_name", "listed", "weight_lb", "rating_off_today", "rating_off_new", "move_off",
               "rating_def_today", "rating_def_new", "move_def", "move_total", "poss_off"]
    for words, key, ascending in (("tallest", "height_in", False), ("shortest", "height_in", True),
                                  ("heaviest", "weight_lb", False), ("lightest", "weight_lb", True)):
        shown = group.sort_values([key, "poss_off"], ascending=[ascending, False]).head(5)
        print(f"\n{label_of(season)}, the five {words} regulars")
        print(shown[columns].round(2).to_string(index=False))


def season_in_progress(new_name: str) -> None:
    published = pd.read_parquet(OUT / "season_ratings_product.parquet")
    published = published[published.season == 2027]
    today = pd.read_parquet(OUT / "season_ratings_today150_2027.parquet")
    new = pd.read_parquet(OUT / f"season_ratings_{new_name}_2027.parquet")
    values = VALUES + ["wosa"]
    check = paired(published, today, values)
    gaps = {value: float((check[f"{value}_new"] - check[f"{value}_today"]).abs().max()) for value in values}
    print("\n=== 2026-27: today's lists rated again against the published rows; every gap must be 0 ===")
    print(", ".join(f"{value} {gap:.1e}" for value, gap in gaps.items()))
    both = paired(today, new, values)
    top20(both, 2027, LISTED, wosa=True)


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--today", default="wing149")
    parser.add_argument("--new", default="oncourt150")
    args = parser.parse_args()
    # the panel holds each player-season twice, one row an end, the same listing in both; listings before 2019-20 are
    # shifted 0.425 inches for the league's change of measure that season, so the bands read the nearest inch
    panel = pd.read_parquet(OUT / "season_panel.parquet", columns=KEYS + ["height_in", "weight_lb"])
    panel = panel.drop_duplicates(KEYS).assign(height_in=lambda frame: frame.height_in.round())
    both = paired(pd.read_parquet(OUT / f"season_ratings_{args.today}.parquet"),
                  pd.read_parquet(OUT / f"season_ratings_{args.new}.parquet"), VALUES)
    NAMES["new"] = args.new
    both.to_csv(OUT / "csv" / f"moves_{args.new}.csv", index=False)
    leaders(both)
    top20(both, 2026, 0)
    bands(both, panel)
    named(both, panel, 2026)
    if (OUT / f"season_ratings_{args.new}_2027.parquet").exists():
        season_in_progress(args.new)
    else:
        print(f"\n2026-27: season_ratings_{args.new}_2027 is not built yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
