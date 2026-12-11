"""The site's files after experiment 151's adoption, checked (the owner, 2026-12-11: "Adopt and publish both
(Recommended)"); after scratch/2026-12-08_wing_defense/site_check149.py.

1. The ratings file against the published table (outputs/season_ratings_product.parquet): every row's offense, defense
   and total must be the table's, rounded as the site rounds them (two decimals), and no row of the site missing from
   the table.
2. Against the ratings file the site showed before (BEFORE): how many rows changed, by era; every season changes.
3. Named players, before and now.
4. The Similarity lists, when the folder AFTER_SIMILAR is given: how many player-seasons' ten nearest changed against
   the site's (BEFORE_SIMILAR), by era; the lists must have been written again.

    .venv/Scripts/python scratch/2026-12-10_body_estimate/site_check151.py AFTER.json BEFORE.json
        [AFTER_SIMILAR BEFORE_SIMILAR]
"""
import json
import sys
from pathlib import Path

import pandas as pd

ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("2027", 2027, 2027))
NAMED = [("Draymond Green", 2016), ("Kevin Durant", 2014), ("Ty Jerome", 2026), ("Victor Wembanyama", 2026),
         ("Nikola Jokić", 2026), ("Michael Jordan", 1997)]


def rows(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    print(f"{path}: built {data['meta'].get('built')}, {len(data['rows'])} rows")
    return pd.DataFrame(data["rows"]).set_index(["s", "id"])


def lists(folder: Path) -> dict:
    """{(player id, season): tuple of the ten nearest pool rows' ids}, from the pool and every season's file."""
    pool = json.loads((folder / "player_seasons.json").read_text(encoding="utf-8"))
    fields = pool["meta"]["fields"]
    entries = [dict(zip(fields, row)) for row in pool["rows"]]
    out = {}
    for path in sorted(folder.glob("[12][0-9][0-9][0-9].json")):
        season_file = json.loads(path.read_text(encoding="utf-8"))
        first = season_file["meta"]["first"]
        for offset, (nearest, _) in enumerate(season_file["rows"]):
            me = entries[first + offset]
            out[(me["id"], me["s"])] = tuple((entries[k]["id"], entries[k]["s"]) for k in nearest)
    print(f"{folder}: built {pool['meta'].get('built')}, {len(entries)} pool rows, {len(out)} lists")
    return out


def main() -> None:
    after, before = rows(sys.argv[1]), rows(sys.argv[2])
    wrong = 0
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
    both = after.index.intersection(before.index)
    print(f"  rows in both files {len(both)}, only now {len(after.index.difference(before.index))}, only before "
          f"{len(before.index.difference(after.index))}")
    for era, first, last in ERAS:
        keys = [key for key in both if first <= key[0] <= last]
        moved = int(sum((after.loc[k, "t"] != before.loc[k, "t"]) for k in keys))
        print(f"  {era}: total changed in {moved} of {len(keys)} rows")
    for name, season in NAMED:
        hit = after[(after.n == name) & (after.index.get_level_values("s") == season)]
        was = before[(before.n == name) & (before.index.get_level_values("s") == season)]
        if len(hit) and len(was):
            print(f"  {name} {season}: offense {was.o.iloc[0]} to {hit.o.iloc[0]}, defense {was.d.iloc[0]} to "
                  f"{hit.d.iloc[0]}, total {was.t.iloc[0]} to {hit.t.iloc[0]}")
    if len(sys.argv) > 4:
        new, old = lists(Path(sys.argv[3])), lists(Path(sys.argv[4]))
        shared = set(new) & set(old)
        for era, first, last in ERAS:
            keys = [key for key in shared if first <= key[1] <= last]
            changed = sum(new[k] != old[k] for k in keys)
            print(f"  Similarity {era}: the ten nearest changed for {changed} of {len(keys)} player-seasons")
        wrong += not any(new[k] != old[k] for k in shared)
    print("ok" if not wrong else f"NOT ok: {wrong} checks failed")
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
