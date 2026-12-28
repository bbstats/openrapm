"""Experiment 156: the registered tables from read156.py's files, and each explanation held against the rule.

    .venv/Scripts/python scratch/2026-12-28_big_men/verdict156.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read156 as r  # noqa: E402

WEIGHTS = r.L.WEIGHTS
BIG = "bigflag"
pd.set_option("display.width", 200)


def summary(v: pd.Series) -> dict:
    if v.isna().any():
        raise SystemExit(f"missing values: {v.index[v.isna()].tolist()}")
    v = v.to_numpy(float)
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return dict(mean=v.mean(), se=se, in_se=v.mean() / se if se else np.nan, above0=int((v > 0).sum()), seasons=len(v))


def big_vs_average(frame: pd.DataFrame, index) -> pd.Series:
    """Big men's lean less the possession-weighted average player's, one value for each `index` entry."""
    wide = frame.pivot(index=index, columns="trait", values="value")
    return wide[BIG] - sum(wide[n] * w for n, w in WEIGHTS.items())


def figures(frame: pd.DataFrame, index, run: str) -> dict:
    """The five registered figures and the lean itself, one value for each `index` entry (a season, or a copy's)."""
    f = frame[(frame.end == "defense") & (frame.run == run)]
    at = lambda model, target, step: f[(f.model == model) & (f.target == target) & (f.step == step)]  # noqa: E731
    left = {s: big_vs_average(at("groups", "target", s), index) for s in ("box_adj", "step3", "shipped")}
    out = {"lean": left["shipped"]}
    # the scale and the shrink: the lean each adds is minus its credit
    if run == "own width":
        scale = big_vs_average(at("groups", "target", "scale"), index) if (f.step == "scale").any() else None
        shrink = left["shipped"] - left["step3"]
        out["shrink alone"] = shrink
        if scale is not None:
            out["pulls toward zero"] = (scale - left["box_adj"]) + shrink
    out["target less as scored"] = left["shipped"] - big_vs_average(at("groups", "scored", "shipped"), index)
    count = at("count", "target", "shipped").pivot(index=index, columns="trait", values="value")
    out["first big man"], out["second big man"] = count.count1, count.count2
    out["first less second"] = count.count1 - count.count2
    for s in r.SPLITS:
        wide = at(s, "target", "shipped").pivot(index=index, columns="trait", values="value")
        if "pq1" in wide:                      # the copies keep the two halves' difference alone
            average = sum(wide[n] * w for n, w in WEIGHTS.items() if n != BIG)
            average = average + (wide[f"low_{s}"] + wide[f"high_{s}"]) / 6
            out[f"{s}: more"], out[f"{s}: less"] = wide[f"high_{s}"] - average, wide[f"low_{s}"] - average
        out[f"{s}: more less fewer"] = wide[f"high_{s}"] - wide[f"low_{s}"]
    return out


def main() -> int:
    real = pd.read_csv(r.OUT / "groups_seasons.csv")
    null = pd.read_parquet(r.OUT / "copies.parquet")
    first = pd.read_csv(r.HOME / r.BUILD / f"groups_by_season_{r.BUILD}.csv")
    first = first[(first.stage == "target_miss") & (first.group == BIG)].set_index("season").against_average_player
    mine = figures(real, "season", "width free")["lean"]
    print(f"against lean150.py, the same figure season by season: largest gap {(mine - first.reindex(mine.index)).abs().max():.1e}")

    own = real[(real.end == "defense") & (real.run == "own width") & (real.model == "groups")]
    for target, label in (("target", "the defense target"), ("scored", "as scored")):
        left = {s: big_vs_average(own[(own.target == target) & (own.step == s)], "season") for s in r.STEPS}
        rows = [dict(what="the games ask for", **summary(left["none"]))]
        rows += [dict(what=f"credited by {k}", **summary(left[a] - left[b])) for k, (a, b) in r.CREDITS.items()]
        rows.append(dict(what="left over: rated too low by", **summary(left["shipped"])))
        gap = (left["none"] - sum(left[a] - left[b] for a, b in r.CREDITS.values()) - left["shipped"]).abs().max()
        print(f"\nread 2, big men against the average player, {label}, own width (adds up to {gap:.0e})")
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    for run in ("own width", "width free"):
        got = figures(real, "season", run)
        copies = figures(null.assign(at=null["copy"].astype(str) + "|" + null.season.astype(str)), "at", run)
        rows = []
        for name, values in got.items():
            row = dict(what=name, **summary(values))
            if name in copies:
                c = copies[name]
                by_copy = c.groupby(c.index.str.split("|").str[0]).mean()
                row |= dict(copies=by_copy.mean(), spread=by_copy.std(ddof=1),
                            spreads_out=(values.mean() - by_copy.mean()) / by_copy.std(ddof=1))
            row["of_the_lean"] = values.mean() / got["lean"].mean()
            row["same_sign"] = max(row["above0"], row["seasons"] - row["above0"])
            rows.append(row)
        print(f"\nread 3, {run}, the defense target")
        print(pd.DataFrame(rows).round(3).to_string(index=False))

    share = pd.read_csv(r.OUT / "big_men_per_five.csv").groupby("big_men").share.mean()
    print("\nshare of defensive possessions by how many big men the five has:", share.round(3).to_dict())

    off = real[(real.end == "offense") & (real.model == "groups") & (real.step == "shipped")]
    print("\nthe offense end, big men against the average player, positive = better than rated")
    print(pd.DataFrame([dict(run=run, target=t, **summary(big_vs_average(g, "season")))
                        for (run, t), g in off.groupby(["run", "target"])]).round(3).to_string(index=False))

    era = pd.read_csv(r.OUT / "eras_seasons.csv")
    sizes = pd.read_csv(r.OUT / "third_sizes.csv").set_index("season")
    print("\nread 4, big men against everyone else")
    rows = []
    for run in ("width free", "own width"):
        for trait in ("listed", "estimate", "guarded"):
            for target in ("target", "scored"):
                part = era[(era.end == "defense") & (era.run == run) & (era.trait == trait) & (era.target == target)
                           & (era.step == "shipped")].set_index("season").value
                for name, (a, b) in {**r.ERAS, "2018-2026": (2018, 2026)}.items():
                    v = part[(part.index >= a) & (part.index <= b)]
                    if len(v) and (trait != "guarded" or name == "2018-2026"):
                        rows.append(dict(run=run, sorted_by=trait, target=target, era=name, **summary(v)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nread 2 by era, tallest third by listed height against everyone else, the defense target, own width")
    part = era[(era.end == "defense") & (era.run == "own width") & (era.trait == "listed") & (era.target == "target")]
    wide = part.pivot(index="season", columns="step", values="value")
    table = pd.DataFrame({"games ask for": wide.none, **{k: wide[a] - wide[b] for k, (a, b) in r.CREDITS.items()},
                          "left over": wide.shipped})
    print(pd.DataFrame({n: table[(table.index >= a) & (table.index <= b)].mean() for n, (a, b) in r.ERAS.items()})
          .T.round(3).to_string())
    print("\nshare of possessions in each group, and of the listed third also in the estimate's third:")
    print(sizes.groupby(pd.cut(sizes.index, [1996, 2006, 2016, 2026], labels=list(r.ERAS)[:3]), observed=True).mean()
          .round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
