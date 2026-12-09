"""The site's ratings file after experiment 149's adoption, checked two ways (2026-12-09).

1. Against the ratings file the site showed before (BEFORE): every row of a season before 2018 must be the same row,
   and the rows of 2018 on are counted by whether they changed.
2. Against the published table (outputs/season_ratings_product.parquet): every row's offense, defense and total must
   be the table's, rounded as the site rounds them (two decimals), and a named player's defense is printed.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/site_check149.py AFTER.json BEFORE.json
"""
import json
import sys

import pandas as pd

FIRST = 2018
NAMED = [("Toumani Camara", 2026), ("Donovan Clingan", 2026), ("Victor Wembanyama", 2026), ("Michael Jordan", 1997)]


def rows(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    print(f"{path}: built {data['meta'].get('built')}, {len(data['rows'])} rows")
    return pd.DataFrame(data["rows"]).set_index(["s", "id"])


def main() -> None:
    after, before = rows(sys.argv[1]), rows(sys.argv[2])
    wrong = 0
    old = after.index.get_level_values("s") < FIRST
    old_before = before.index.get_level_values("s") < FIRST
    a, b = after[old].sort_index(), before[old_before].sort_index()
    same_old = a.index.equals(b.index) and all(
        (a[c].fillna(-99) == b[c].fillna(-99)).all() for c in a.columns if c in b.columns)
    print(f"seasons before {FIRST}: {len(a)} rows, {'every one as before' if same_old else 'DIFFERENT from before'}")
    wrong += not same_old
    for season in sorted(set(after.index.get_level_values('s')[~old])):
        x, y = after.xs(season, level="s"), before.xs(season, level="s")
        both = x.index.intersection(y.index)
        moved = int((x.loc[both, "d"] != y.loc[both, "d"]).sum())
        print(f"  {season}: {len(x)} rows now, {len(y)} before, defense changed in {moved} of {len(both)}")
    table = pd.read_parquet("outputs/season_ratings_product.parquet").set_index(["season", "player_id"])
    joined = after.join(table[["rating_off", "rating_def", "rating_total"]].rename_axis(["s", "id"]), how="left")
    missing = int(joined.rating_total.isna().sum())
    for short, long in (("o", "rating_off"), ("d", "rating_def"), ("t", "rating_total")):
        off = (joined[short] - joined[long]).abs()
        bad = int((off > 0.0051).sum())
        print(f"  {short} against the published table's {long}: largest difference {off.max():.4f}, rows off {bad}")
        wrong += bad > 0
    print(f"  rows of the site not in the published table: {missing}")
    wrong += missing > 0
    for name, season in NAMED:
        hit = after[(after.n == name) & (after.index.get_level_values("s") == season)]
        was = before[(before.n == name) & (before.index.get_level_values("s") == season)]
        if len(hit) and len(was):
            print(f"  {name} {season}: defense {was.d.iloc[0]} before, {hit.d.iloc[0]} now; total {was.t.iloc[0]} "
                  f"before, {hit.t.iloc[0]} now")
    print("ok" if not wrong else f"NOT ok: {wrong} checks failed")
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    main()
