"""Experiment 149's tables into the published ones (the owner, 2026-12-09, through the question tool: "Adopt and
publish (Recommended)", the option that read "The site shows the new ratings and WOSA from 2017-18 on ...  Seasons
before 2017-18 keep today's numbers").  Each published file keeps its rows of the seasons through 2016-17 and takes
the full build's, product149's, of 2017-18 on.  The full build left 1997 to 2013 as published to 1e-12 and moved 2014
to 2017 by up to 0.013, through step 4 alone: their multipliers read 2018's held-back games.  Those four seasons keep
the published rows too.

    copy149.py check     what a write would change; nothing written
    copy149.py write     the six files, the ones before kept as *_before_wing149*; run under the lock by copy149.sh
    copy149.py verify    the six files against the two they were made from; exit 1 when a row is neither's

The tables go through commands.build.replace_season_rows, the function `openrapm build --replace-seasons` puts a
morning's season in with.  The two csv files are joined line by line, so no number is written again.
"""
import csv
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

from openrapm.commands.build import replace_season_rows

FIRST = 2018                      # the first season whose rows are the full build's
OUT = Path("outputs")
TABLES = ["", "_regular", "_step3", "_step4"]
CSVS = [("season_ratings_product{}_step4_multipliers.csv", "season_ratings_product_step4_multipliers{}.csv"),
        ("wins_product{}_seasons.csv", "wins_product_seasons{}.csv")]
KEYS = ["season", "player_id"]


def table_paths(suffix: str) -> tuple[Path, Path, Path]:
    """(the published table, the full build's, the copy kept of the published one)."""
    return (OUT / f"season_ratings_product{suffix}.parquet", OUT / f"season_ratings_product149{suffix}.parquet",
            OUT / f"season_ratings_product{suffix}_before_wing149.parquet")


def csv_paths(pair: tuple) -> tuple[Path, Path, Path]:
    named, kept = pair
    return OUT / "csv" / named.format(""), OUT / "csv" / named.format("149"), OUT / "csv" / kept.format("_before_wing149")


def csv_lines(path: Path) -> tuple[str, list]:
    """(the header line, [(season, the line as written)]), line ends kept."""
    lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)
    at = next(csv.reader([lines[0]])).index("season")
    return lines[0], [(int(float(next(csv.reader([line]))[at])), line) for line in lines[1:] if line.strip()]


def joined_csv(old: Path, new: Path) -> str:
    head, kept = csv_lines(old)
    new_head, fresh = csv_lines(new)
    if next(csv.reader([head])) != next(csv.reader([new_head])):
        raise SystemExit(f"{old.name} and {new.name} have other columns")
    rows = [(season, line) for season, line in kept if season < FIRST] + [(s, line) for s, line in fresh if s >= FIRST]
    seasons = [season for season, _ in rows]
    if seasons != sorted(seasons) or len(set(seasons)) != len(seasons) or seasons != [s for s, _ in kept]:
        raise SystemExit(f"{old.name}: the joined seasons {seasons} are not the published file's, one line each")
    end = "\r\n" if head.endswith("\r\n") else "\n"
    return head + "".join(line.rstrip("\r\n") + end for _, line in rows)


def joined_table(old: pd.DataFrame, new: pd.DataFrame, what: str) -> pd.DataFrame:
    if not old[KEYS].reset_index(drop=True).equals(new[KEYS].reset_index(drop=True)):
        raise SystemExit(f"{what}: the full build's rows are not the published table's players, in its order")
    out = replace_season_rows(old, new[new.season >= FIRST], what)
    if not out[KEYS].equals(old[KEYS].reset_index(drop=True)) or list(out.dtypes) != list(old.dtypes):
        raise SystemExit(f"{what}: the joined table's rows or column types are not the published table's")
    return out


def check() -> int:
    for suffix in TABLES:
        path, built, _ = table_paths(suffix)
        old, new = pd.read_parquet(path), pd.read_parquet(built)
        out = joined_table(old, new, path.name)
        moved = (out.rating_total - old.rating_total).abs()
        print(f"{path.name}: {len(out)} rows; seasons before {FIRST} as published "
              f"{out[out.season < FIRST].equals(old[old.season < FIRST].reset_index(drop=True))}; from {FIRST} the "
              f"total moves a median {moved[out.season >= FIRST].median():.3f}, the largest "
              f"{moved[out.season >= FIRST].max():.3f}")
    for pair in CSVS:
        path, built, _ = csv_paths(pair)
        text = joined_csv(path, built)
        print(f"{path.name}: {len(text.splitlines()) - 1} seasons, {len(text)} characters")
    return 0


def write() -> int:
    if os.environ.get("OPENRAPM_WRITE_PUBLISHED") != "1":
        raise SystemExit("this writes the published tables: OPENRAPM_WRITE_PUBLISHED=1 before it, under the lock "
                         "(copy149.sh)")
    made = [(table_paths(suffix), joined_table(pd.read_parquet(table_paths(suffix)[0]),
                                               pd.read_parquet(table_paths(suffix)[1]), table_paths(suffix)[0].name))
            for suffix in TABLES]
    texts = [(csv_paths(pair), joined_csv(*csv_paths(pair)[:2])) for pair in CSVS]
    for (path, _, kept), _ in [*made, *texts]:       # every copy first, so a stop leaves the published files whole
        if kept.exists():
            raise SystemExit(f"{kept} exists: a write has run before; `verify` says where the files stand")
    for (path, _, kept), _ in [*made, *texts]:
        shutil.copy2(path, kept)
    for (path, _, _), table in made:
        part = path.with_suffix(".parquet.part")
        table.to_parquet(part, index=False)
        part.replace(path)
        print(f"wrote {path}")
    for (path, _, _), text in texts:
        part = path.with_suffix(".csv.part")
        part.write_bytes(text.encode("utf-8"))
        part.replace(path)
        print(f"wrote {path}")
    return 0


def verify() -> int:
    bad = 0
    for suffix in TABLES:
        path, built, kept = table_paths(suffix)
        now, new, old = pd.read_parquet(path), pd.read_parquet(built), pd.read_parquet(kept)
        early = now[now.season < FIRST].reset_index(drop=True).equals(old[old.season < FIRST].reset_index(drop=True))
        late = now[now.season >= FIRST].reset_index(drop=True).equals(new[new.season >= FIRST].reset_index(drop=True))
        same = list(now.columns) == list(old.columns) and list(now.dtypes) == list(old.dtypes) and len(now) == len(old)
        print(f"{path.name}: seasons before {FIRST} the published rows {early}; from {FIRST} the full build's {late}; "
              f"columns, types and row count as published {same}")
        bad += not (early and late and same)
    for pair in CSVS:
        path, built, kept = csv_paths(pair)
        (head, now), (_, new), (old_head, old) = csv_lines(path), csv_lines(built), csv_lines(kept)
        strip = lambda rows, keep: [(s, line.rstrip("\r\n")) for s, line in rows if keep(s)]      # noqa: E731
        early = strip(now, lambda s: s < FIRST) == strip(old, lambda s: s < FIRST)
        late = strip(now, lambda s: s >= FIRST) == strip(new, lambda s: s >= FIRST)
        print(f"{path.name}: seasons before {FIRST} the published lines {early}; from {FIRST} the full build's {late}; "
              f"the header as published {head.rstrip() == old_head.rstrip()}")
        bad += not (early and late and head.rstrip() == old_head.rstrip())
    print("ok: every row is the published one before 2018 and the full build's from 2018" if not bad
          else f"NOT AS MEANT: {bad} files")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit({"check": check, "write": write, "verify": verify}[sys.argv[1]]())
