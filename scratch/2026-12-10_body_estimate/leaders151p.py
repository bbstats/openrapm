"""Read-only: experiment 151's full build, `product151`, against the published tables as they stood when the build
started (outputs/product151/published_at_start/, copied there by product151.sh), after
scratch/2026-12-08_wing_defense/leaders149.py.  The registered readings of notes/DECISIONS.md, "Experiment 151:
adopted":

  1. every season moves: the median and largest move at step 3, step 4 and in the final table, by span
  2. every season's top-rated player and WOSA leader in both tables
  3. regulars of 1997-2026: the move of the total and of each end beside the test build's (est151a less wing149)
  4. the move by listed height band and era, each end, regulars, beside the test build's
  5. the 2025-26 top 20, and the 2026-27 top 20 of 250 or more offensive possessions, of either table

Writes outputs/csv/leaders151_product.csv (one row a season) and outputs/csv/moves151_product.csv (every player-season
in both tables).
    .venv/Scripts/python scratch/2026-12-10_body_estimate/leaders151p.py [--new product151]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
START = OUT / "product151" / "published_at_start"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)
KEYS = ["season", "player_id"]
VALUES = ["rating_off", "rating_def", "rating_total", "wosa", "box_adj_def", "box_adj_off"]
SPANS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("2027", 2027, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))
BANDS = ((0, 74, "6'2\" or shorter"), (75, 78, "6'3\" to 6'6\""), (79, 81, "6'7\" to 6'9\""),
         (82, 99, "6'10\" or taller"))
REGULAR, BIG_MOVE, LISTED = 1000, 0.5, 250
TEST_NEW, TEST_TODAY = "est151a", "wing149"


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
    table.to_csv(OUT / "csv" / "leaders151_product.csv", index=False)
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


def test_moves() -> pd.DataFrame:
    """The test build's move, est151a less wing149, per player-season: move_test_off, _def, _total."""
    new = pd.read_parquet(OUT / f"season_ratings_{TEST_NEW}.parquet")
    old = pd.read_parquet(OUT / f"season_ratings_{TEST_TODAY}.parquet")
    columns = ["rating_off", "rating_def", "rating_total"]
    joined = new[KEYS + columns].merge(old[KEYS + columns], on=KEYS, suffixes=("_n", "_o"))
    return pd.DataFrame({**{key: joined[key] for key in KEYS},
                         **{f"move_test_{c[7:]}": joined[f"{c}_n"] - joined[f"{c}_o"] for c in columns}})


def regulars(both: pd.DataFrame, test: pd.DataFrame) -> None:
    part = both[(both.poss_off >= REGULAR) & both.season.between(1997, 2026)].copy()
    rows = []
    for value in ("rating_total", "rating_off", "rating_def", "wosa"):
        gap = (part[f"{value}_new"] - part[f"{value}_today"]).abs()
        rows.append({"value": value, "median": gap.median(), "ninetieth percentile": gap.quantile(0.9),
                     "largest": gap.max(), f"{BIG_MOVE} or more": int((gap >= BIG_MOVE).sum())})
    print(f"\n=== regulars of {REGULAR:,} or more offensive possessions, 1997-2026: {len(part):,} player-seasons ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for end in ("total", "off", "def"):
        part[f"move_{end}"] = part[f"rating_{end}_new"] - part[f"rating_{end}_today"]
    shown = part.reindex(part.move_total.abs().sort_values(ascending=False).index).head(12)
    shown = shown.assign(season=shown.season.map(label_of))
    print("\nthe twelve largest moves of the total among them")
    print(shown[["season", "player_name", "rating_total_today", "rating_total_new", "move_total", "move_off",
                 "move_def", "wosa_today", "wosa_new", "poss_off"]].round(2).to_string(index=False))
    joined = part.merge(test, on=KEYS)
    print(f"\n=== the move beside the test build's ({TEST_NEW} less {TEST_TODAY}), {len(joined):,} regulars ===")
    rows = []
    for end in ("total", "off", "def"):
        here, there = joined[f"move_{end}"], joined[f"move_test_{end}"]
        rows.append({"end": end, "correlation": np.corrcoef(here, there)[0, 1], "sd here": here.std(),
                     "sd in the test build": there.std(), "sd ratio": here.std() / there.std(),
                     "median gap": (here - there).abs().median(), "largest gap": (here - there).abs().max()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def bands(both: pd.DataFrame, test: pd.DataFrame, panel: pd.DataFrame) -> None:
    joined = both.merge(panel, on=KEYS, how="left").merge(test, on=KEYS, how="left")
    joined["move_off"] = joined.rating_off_new - joined.rating_off_today
    joined["move_def"] = joined.rating_def_new - joined.rating_def_today
    rows = []
    for end, poss in (("off", "poss_off"), ("def", "poss_def")):
        regulars = joined[(joined[poss] >= REGULAR) & joined.season.between(1997, 2026)]
        for low, high, words in BANDS:
            inside = regulars[regulars.height_in.between(low, high)]
            for era, first, last in ERAS:
                part = inside[inside.season.between(first, last)]
                rows.append({"end": "offense" if end == "off" else "defense", "listed height": words, "era": era,
                             "player-seasons": len(part), "mean move": part[f"move_{end}"].mean(),
                             "mean move, test build": part[f"move_test_{end}"].mean(),
                             "median move": part[f"move_{end}"].median(),
                             "largest down": part[f"move_{end}"].min(), "largest up": part[f"move_{end}"].max()})
    print(f"\n=== who moves by listed height, regulars of {REGULAR:,} or more possessions on that end, 1997-2026; "
          f"points per 100, new less published; on defense above 0 is better defense ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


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
        shown = group.sort_values("change", ascending=ascending).head(6)
        print(f"{label_of(season)} largest moves of the total, {words}")
        print(shown[["player_name", "rating_off_today", "rating_off_new", "rating_def_today", "rating_def_new",
                     "rating_total_today", "rating_total_new", "change", "poss_off"]].round(2).to_string(index=False))
    wosa = group.sort_values("wosa_new", ascending=False).head(8)
    print(f"{label_of(season)} WOSA, the first eight of the new build")
    print(wosa[["player_name", "wosa_today", "wosa_new", "rating_total_today", "rating_total_new"]].round(2)
          .to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--new", default="product151")
    args = parser.parse_args()
    for suffix in ("_step3", "_step4"):
        print(f"\n--- season_ratings_{args.new}{suffix} against the published one ---")
        both = paired(pd.read_parquet(START / f"season_ratings_product{suffix}.parquet"),
                      pd.read_parquet(OUT / f"season_ratings_{args.new}{suffix}.parquet"), ["rating_off", "rating_def"])
        spans(both, ["rating_off", "rating_def"], f"how far a rating moves at {suffix[1:]}, every player")
    print(f"\n--- season_ratings_{args.new}, the final table, against the published one ---")
    both = paired(pd.read_parquet(START / "season_ratings_product.parquet"),
                  pd.read_parquet(OUT / f"season_ratings_{args.new}.parquet"), VALUES)
    both.to_csv(OUT / "csv" / "moves151_product.csv", index=False)
    spans(both, ["rating_off", "rating_def", "rating_total", "wosa"], "how far the final rating and WOSA move")
    leaders(both)
    test = test_moves()
    regulars(both, test)
    # the panel holds each player-season twice, one row an end, the same listing in both; listings before 2019-20 are
    # shifted 0.425 inches for the league's change of measure that season, so the bands read the nearest inch
    panel = pd.read_parquet(OUT / "season_panel.parquet", columns=KEYS + ["height_in", "weight_lb"])
    panel = panel.drop_duplicates(KEYS).assign(height_in=lambda frame: frame.height_in.round())
    bands(both, test, panel)
    top20(both, 2026, 0)
    top20(both, 2027, LISTED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
