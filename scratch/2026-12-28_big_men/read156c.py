"""Experiment 156, read 7 (notes/DECISIONS.md, "Experiment 156"): the pulls toward zero kept off the gap between big men
and everyone else.  Read-only.  Beside it, the three-point part of the 30-season lean, paired by season.

    .venv/Scripts/python scratch/2026-12-28_big_men/read156c.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read156 as r  # noqa: E402
from read156 import lean, one_thread, rv, use_utf8, wd  # noqa: E402
from read156b import SEASONS, SORTS, by_era, summary  # noqa: E402

pd.set_option("display.width", 200)


def shipped_defense() -> dict:
    """{(season, repeat, set): {player: the shipped defense rating, positive good}}, by 05_extract.py's own calls."""
    m154 = lean.checks()
    wowy = m154._load("wowy_check", "151_wowy.py")
    from openrapm.data.config import resolve
    cfg = wd.config()
    outputs = resolve(cfg, "outputs")
    within = resolve(cfg, "within") if "within" in cfg.get("paths", {}) else outputs / "within"
    spec = argparse.Namespace(folds=r.BUILD, first=1997, last=2026, step4_from="", trade=0, null=0, save_rows="")
    inputs = m154.run_inputs(spec, cfg, within, wowy)
    out = {}
    for fold in inputs.folds:
        step4 = m154.step4_of(fold, inputs.multipliers, inputs.layer)
        allowed = wowy.stage_ratings(inputs.audit, fold, step4)["step4"][1]
        games = dict(zip(fold.rows["D"].player_id, fold.rows["D"].u_def))
        out[(fold.season, fold.repeat, fold.fold)] = ({p: -v for p, v in allowed.items()}, games)
    return out


def main() -> int:
    use_utf8()
    wd.low_priority()
    from openrapm.data.designs import DesignCache
    lean.STINTS, lean.fold_file, rv.FILE_COLUMNS = r.HOME / r.BUILD / "stints", r.L.fold_file_of(r.BUILD), r.TRAITS
    started, rows = time.time(), []
    with one_thread():
        ratings = shipped_defense()
        print(f"  the shipped ratings of {len(ratings)} held-back sets ({time.time() - started:.0f}s)", flush=True)
        cache = DesignCache(wd.config(), keep=4)
        for season in SEASONS:
            data, by_fold = r.load(season, cache, False)
            for sort, column in SORTS.items():
                blocks, levels, gap = [], [], 0.0
                for fold in data.folds:
                    table = by_fold[(fold.repeat, fold.fold)]
                    shipped, games = ratings[(season, fold.repeat, fold.fold)]
                    after = pd.Series(shipped).reindex(table.index)
                    before = table.second_prior_raw_def + pd.Series(games).reindex(table.index)
                    # the sum over a five of the per-player ratings is the extract's own column
                    whole = np.isin(fold.where["d"], np.flatnonzero(after.notna().to_numpy())).all(axis=1)
                    five = lean.lineup_sum(-np.nan_to_num(after.to_numpy(float))[:, None], fold.where["d"])[:, 0]
                    gap = max(gap, float(np.abs(five - fold.stints.rating_sum_def.to_numpy(float))[whole].max()))
                    flag = r.third(table[column].to_numpy(float), fold.poss)
                    ok = after.notna().to_numpy() & before.notna().to_numpy()
                    apart = [np.average(v.to_numpy(float)[ok & (flag == 1)], weights=np.maximum(fold.poss[ok & (flag == 1)], 1e-9))
                             - np.average(v.to_numpy(float)[ok & (flag == 0)], weights=np.maximum(fold.poss[ok & (flag == 0)], 1e-9))
                             for v in (before, after)]
                    levels.append(apart)
                    lift = (apart[0] - apart[1]) * lean.lineup_sum(flag[:, None].copy(), fold.where["d"])
                    blocks.append(fold.project(-lift)[:, 0])          # in points allowed
                assert gap < 1e-3, f"{season}: the per-player ratings miss the extract's sums by {gap}"
                x, w = np.concatenate(blocks), data.w
                for target in ("scored", "target"):
                    y = data.y[f"{target}|shipped"]
                    change = float((np.sum(w * (y - x) ** 2) - np.sum(w * y ** 2)) / w.sum())
                    rows.append(dict(season=season, sort=sort, scored_on=target, before=np.mean([a for a, _ in levels]),
                                     after=np.mean([b for _, b in levels]), change=change))
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(r.OUT / "gap_kept_seasons.csv", index=False)
    print("\nread 7, the gap between big men and everyone else left as it was before the pulls: the change in the error, "
          "negative better")
    table = []
    for (sort, target), part in frame.groupby(["sort", "scored_on"], sort=False):
        part = part.set_index("season")
        for era, v in by_era(part.change).items():
            table.append(dict(sort=sort, scored_on=target, era=era, gap_before=part.before.reindex(v.index).mean(),
                              gap_after=part.after.reindex(v.index).mean(), **summary(v)))
    print(pd.DataFrame(table).round(3).to_string(index=False))

    era = pd.read_csv(r.OUT / "eras_seasons.csv")
    era = era[(era.end == "defense") & (era.run == "own width") & (era.step == "shipped") & (era.trait != "guarded")]
    wide = era.pivot(index=["trait", "season"], columns="target", values="value")
    print("\nthe three-point and free-throw parts of the 30-season lean, as scored less the defense target, own width")
    for trait in SORTS:
        for label, a, b in (("three-point part", "ft", "target"), ("free-throw part", "scored", "ft")):
            print(pd.DataFrame([dict(sort=trait, part=label, era=e, **summary(v)) for e, v in
                                by_era((wide[a] - wide[b]).loc[trait]).items()]).round(3).to_string(index=False))
    print(f"done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
