"""Experiment 156, reads 5 and 6 (notes/DECISIONS.md, "Experiment 156", the follow-up reads).  Read-only.

    .venv/Scripts/python scratch/2026-12-28_big_men/read156b.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read156 as r  # noqa: E402
from read156 import lean, one_thread, rv, use_utf8, wd  # noqa: E402

SORTS = {"listed": "height_in", "estimate": "height_in_from_stats"}
SEASONS = list(range(1997, 2027))
pd.set_option("display.width", 200)


def summary(v: pd.Series) -> dict:
    assert not v.isna().any()
    v = v.to_numpy(float)
    se = v.std(ddof=1) / np.sqrt(len(v))
    return dict(mean=v.mean(), se=se, in_se=v.mean() / se, below0=int((v < 0).sum()), seasons=len(v))


def by_era(values: pd.Series) -> dict:
    return {name: values[(values.index >= a) & (values.index <= b)] for name, (a, b) in r.ERAS.items()}


def main() -> int:
    use_utf8()
    wd.low_priority()
    from openrapm.data.designs import DesignCache
    lean.STINTS, lean.fold_file, rv.FILE_COLUMNS = r.HOME / r.BUILD / "stints", r.L.fold_file_of(r.BUILD), r.TRAITS
    lean.checks().stop_on_stale_pieces(wd.config(), SEASONS)
    started, factors, sums = time.time(), [], {}
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        for season in SEASONS:
            data, by_fold = r.load(season, cache, False)
            free = [lean.ALL_FREE.index(n) for n in lean.RUNS["own width"]]
            for sort, column in SORTS.items():
                blocks, flags = [], []
                for fold in data.folds:
                    table = by_fold[(fold.repeat, fold.fold)]
                    flag = r.third(table[column].to_numpy(float), fold.poss)
                    rating = np.nan_to_num(table.second_prior_raw_def.to_numpy(float))
                    group = np.zeros(len(rating))
                    for g in (0.0, 1.0):
                        group[flag == g] = np.average(rating[flag == g], weights=np.maximum(fold.poss[flag == g], 1e-9))
                    # points allowed: a factor of 1 is the rating as it stands
                    five = lean.lineup_sum(-np.column_stack([group, rating - group]), fold.where["d"])
                    big = lean.lineup_sum(np.column_stack([flag, flag]), fold.where["d"])[:, :1]
                    block = fold.project(np.column_stack([five, big]))
                    blocks.append(block[:, :2])
                    flags.append(block[:, 2])
                x, b = np.vstack(blocks), np.concatenate(flags)
                w = data.w
                z = np.column_stack([x, data.free["shipped"][:, free]])
                for target in ("target", "scored"):
                    coef = np.linalg.pinv((z * w[:, None]).T @ z, hermitian=True) @ ((z * w[:, None]).T @ data.y[f"{target}|none"])
                    factors.append(dict(season=season, sort=sort, target=target, group=coef[0], own=coef[1]))
                    y = data.y[f"{target}|shipped"]
                    sums[(season, sort, target)] = (float(np.sum(w * b * b)), float(np.sum(w * b * y)), float(w.sum()),
                                                    float(np.sum(w * y * y)))
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    factors = pd.DataFrame(factors)
    factors.to_csv(r.OUT / "factors_seasons.csv", index=False)
    print("\nread 5, what the held-back games would multiply each part of the defense rating before the pulls by")
    rows = []
    for (sort, target), part in factors.groupby(["sort", "target"], sort=False):
        part = part.set_index("season")
        for era in r.ERAS:
            g, o = by_era(part.group)[era], by_era(part.own)[era]
            d = summary(g - o)
            rows.append(dict(sort=sort, target=target, era=era, group=g.mean(), group_se=summary(g)["se"], own=o.mean(),
                             own_se=summary(o)["se"], group_less_own=d["mean"], se=d["se"], in_se=d["in_se"],
                             group_higher=d["seasons"] - d["below0"], seasons=d["seasons"]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nread 6, one level for the big men, fitted on the other 29 seasons: the change in the error, negative better")
    rows, saved = [], []
    for sort in SORTS:
        for target in ("scored", "target"):
            change, levels = {}, {}
            for season in SEASONS:
                bb = sum(sums[(s, sort, "target")][0] / sums[(s, sort, "target")][2] for s in SEASONS if s != season)
                by = sum(sums[(s, sort, "target")][1] / sums[(s, sort, "target")][2] for s in SEASONS if s != season)
                level = by / bb                       # fitted on the defense target, as the rating is
                s2, sy, sw, _ = sums[(season, sort, target)]
                change[season], levels[season] = (level ** 2 * s2 - 2 * level * sy) / sw, -level
                saved.append(dict(season=season, sort=sort, target=target, level=-level, change=change[season],
                                  error=sums[(season, sort, target)][3] / sw))
            for era, v in by_era(pd.Series(change)).items():
                rows.append(dict(sort=sort, scored_on=target, era=era, level=np.mean(list(levels.values())), **summary(v)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(saved).to_csv(r.OUT / "level_change_seasons.csv", index=False)
    # added after reads 5 to 7, no rule on it: the level fitted as scored instead, and the best any one level could do
    rows = []
    for sort in SORTS:
        k = (sort, "scored")
        ratio = lambda keep: (sum(sums[(s, *k)][1] / sums[(s, *k)][2] for s in keep)               # noqa: E731
                              / sum(sums[(s, *k)][0] / sums[(s, *k)][2] for s in keep))
        out = {}
        for s in SEASONS:
            level = ratio([o for o in SEASONS if o != s])
            s2, sy, sw, _ = sums[(s, *k)]
            out[s] = (level ** 2 * s2 - 2 * level * sy) / sw
        best = ratio(SEASONS)
        top = {s: (best ** 2 * sums[(s, *k)][0] - 2 * best * sums[(s, *k)][1]) / sums[(s, *k)][2] for s in SEASONS}
        for era, v in by_era(pd.Series(out)).items():
            rows.append(dict(sort=sort, era=era, level=-best, **summary(v), best_in_hindsight=by_era(pd.Series(top))[era].mean()))
    print("\nafter the fact: the level fitted as scored on the other 29 seasons, scored as scored")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
