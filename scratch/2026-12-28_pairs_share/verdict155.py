"""Experiment 155: the registered rule read off the checks' files, and the readings shown beside it (notes/DECISIONS.md).
Read-only.   verdict155.py [NAME ...]   (default share155a share155b)"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
NAMES = sys.argv[1:] or ["share155a", "share155b"]
OUT = Path("outputs")
ERAS = ["1997-2006", "2007-2016", "2017-2026", "all seasons"]
LIMIT = {"1997-2006": -0.018, "2007-2016": 0.0, "2017-2026": 0.0, "all seasons": -0.005}


def table(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"season_ratings_{name}.parquet")


def year_over_year(tag: str, name: str, column: str = "tg") -> tuple:
    """(mean change, z, readings better) of `name` less the file's incumbent, both directions, as check 63 pairs them."""
    scores = pd.read_parquet(OUT / f"yoy_{tag}.parquet")
    system, direction = scores.system.str.rsplit(":", n=1).str[0], scores.system.str.rsplit(":", n=1).str[1]
    wide = scores.assign(system=system, direction=direction).pivot(index=["held_out", "direction"], columns="system", values=column)
    diff = wide[name] - wide["incumbent"]
    return diff.mean(), diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))), int((diff < 0).sum()), len(diff)


def spread(values: pd.Series, weights: pd.Series) -> float:
    return float(np.sqrt(np.average((values - np.average(values, weights=weights)) ** 2, weights=weights)))


def spreads(name: str, against: str) -> list:
    """The regulars' spread over `against`'s, mean of the 30 seasons, offense and defense (matched152.py's method)."""
    mine, base, out = table(name), table(against), []
    for column, poss in (("rating_off", "poss_off"), ("rating_def", "poss_def")):
        ratios = []
        for season, group in mine.groupby("season"):
            regulars = group[group[poss] >= 1000].set_index("player_id")
            other = base[base.season == season].set_index("player_id")
            keep = regulars.index.intersection(other.index)
            weights = regulars.loc[keep, poss].astype(float)
            ratios.append(spread(regulars.loc[keep, column], weights) / spread(other.loc[keep, column], weights))
        out.append(float(np.mean(ratios)))
    return out


def folds_match(name: str) -> str:
    """Every whole season `openrapm folds` rated again, against the step-3 table: the largest gap over the 30."""
    lines = re.findall(r"^\s+(\d{4}) reproduction: rating max diff (\S+) / (\S+), raw prior (\S+) / (\S+);",
                       (OUT / f"{name}_chain.log").read_text(encoding="utf-8", errors="replace"), re.M)
    gaps = [float(value) for line in lines for value in line[1:]]
    return f"{len({line[0] for line in lines})} seasons, largest gap {max(gaps):.1e}"


for name in NAMES:
    print(f"\n================ {name}")
    print("held-back sets rated at the table's own share:", folds_match(name))
    wowy = pd.read_csv(OUT / "csv" / f"wowy_{name}_eras.csv")
    wowy = wowy[(wowy.stage == "step4") & (wowy.slice == "all") & (wowy.system != wowy.reference)]
    reference = wowy.reference.iloc[0]
    print(f"within-season, against {reference}, below 0 is better")
    print(wowy[["system", "era", "mean_change", "se", "z", "seasons_better", "seasons"]].round(3).to_string(index=False))
    mine = wowy[wowy.system == name].set_index("era").mean_change
    first = all(mine[era] < LIMIT[era] for era in ERAS)
    second = True
    for tag, against in ((name, "poly152"), (f"{name}_vs_est151a", "est151a")):
        if not (OUT / f"yoy_{tag}.parquet").exists():
            print(f"year over year against {against}: no file"); second = False
            continue
        for column, label in (("tg", "team-game"), ("mse", "stint")):
            change, z, better, count = year_over_year(tag, name, column)
            print(f"year over year as built, {label}, against {against}: {change:+.4f}, z {z:+.2f}, {better} of {count}")
            second &= column != "tg" or z <= 2.0
    for against in ("poly152", "est151a"):
        print(f"regulars' spread against {against}: offense {spreads(name, against)[0]:.4f}, defense {spreads(name, against)[1]:.4f}")
    print(f"RULE: part 1, within-season, {'holds' if first else 'FAILS'}; part 2, year over year, {'holds' if second else 'FAILS'}")

    new, today = table(name), table("poly152")
    both = new.merge(today, on=["season", "player_id"], suffixes=("", "_today"))
    regular = both[both.poss_off >= 1000]
    move = (regular.rating_total - regular.rating_total_today).abs()
    print(f"regulars' totals move a median {move.median():.3f}, ninetieth percentile {move.quantile(.9):.3f}, largest {move.max():.3f}")
    for season in sorted(new.season.unique()):
        a, b = (frame[frame.season == season].nlargest(2, "rating_total") for frame in (new, today))
        if a.player_id.iloc[0] != b.player_id.iloc[0]:
            print(f"  top-rated player {season}: {b.player_name.iloc[0]} {b.rating_total.iloc[0]:.2f} -> "
                  f"{a.player_name.iloc[0]} {a.rating_total.iloc[0]:.2f} over {a.player_name.iloc[1]} {a.rating_total.iloc[1]:.2f}")
    a, b = (frame[frame.season == 2026].nlargest(20, "rating_total").reset_index(drop=True) for frame in (new, today))
    side = pd.DataFrame({"today": b.player_name, "total today": b.rating_total.round(2), "new": a.player_name,
                         "total new": a.rating_total.round(2)})
    side.index += 1
    print(side.to_string())
    print("in the top 20 of one table alone:", set(a.player_name) ^ set(b.player_name) or "nobody")
