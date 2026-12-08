"""Review 2, probe 5: the study's tail (the top fifth of perimeter defenders by attackers_guarded_self_creation_per100,
one of them on the floor, the small and big groups free beside it) split into the part the defense rating is fitted
to, the three-point part the target takes off, and free-throw luck; the same for the top and the bottom fifth by
assignment; the stoppers against the average player; and who the top and the bottom regulars are.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402
from rv import lean, wd  # noqa: E402
import p3_channels as p3  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

PADDED = "attackers_guarded_self_creation_per100"
HEIGHT = "attackers_guarded_height_in"
STAGES = ("miss", "target_miss", "three_part", "ft_luck")
FOLD_ORDER = [(r, f) for r in range(3) for f in range(4)]
NAMES = ["gtop", "atop", "abottom", "small", "big"]


def thirds(values, poss):
    ok = np.isfinite(values) & (poss > 0)
    order = np.argsort(values[ok], kind="stable")
    share = np.cumsum(poss[ok][order]) / poss[ok].sum()
    small, big = np.zeros(len(values)), np.zeros(len(values))
    index = np.flatnonzero(ok)[order]
    small[index[share <= 1 / 3]] = 1.0
    big[index[share > 2 / 3]] = 1.0
    return small, big


def top_share(values, poss, member, share):
    ok = member & np.isfinite(values) & (poss > 0)
    order = np.argsort(-values[ok], kind="stable")
    held = np.cumsum(poss[ok][order]) / poss[ok].sum()
    flag = np.zeros(len(values))
    flag[np.flatnonzero(ok)[order][held <= share]] = 1.0
    return flag


def flags(table: pd.DataFrame, poss: np.ndarray) -> np.ndarray:
    height = table[HEIGHT].to_numpy(float)
    small, big = thirds(height, poss)
    perimeter = np.isfinite(height) & (big == 0)
    a = table.assignment.to_numpy(float)
    return np.column_stack([top_share(table[PADDED].to_numpy(float), poss, perimeter, 0.2),
                            top_share(a, poss, perimeter, 0.2), top_share(-a, poss, perimeter, 0.2), small, big])


def main() -> int:
    use_utf8()
    wd.low_priority()
    from openrapm.data.designs import DesignCache
    started = time.time()
    rows = []
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        for season in rv.SEASONS:
            tables = rv.raw_tables(season)
            by_fold = dict(zip(FOLD_ORDER, tables))
            designs = {"pts": cache.season(season, "pts"), "ft": cache.season(season, p3.FT),
                       "def": cache.season(season, p3.DEF)}
            at = designs["pts"].rows.reset_index()
            place = pd.Series(at["index"].to_numpy(), index=pd.MultiIndex.from_arrays(
                [at["stint"].to_numpy(np.int64), at.is_home_off.to_numpy().astype(np.int64)]))
            data = rv.load_season(season)
            pieces = {name: [] for name in STAGES}
            for fold in data.folds:
                g = fold.stints
                key = pd.MultiIndex.from_arrays([g.stint.to_numpy(np.int64), g.is_home_off.to_numpy().astype(np.int64)])
                comp = p3.components(g, place.reindex(key).to_numpy().astype(np.int64), designs,
                                     {"p2": 0.5, "p3": 0.36, "pf": 0.78})
                block = fold.project(np.column_stack([comp[name] for name in STAGES]))
                for j, name in enumerate(STAGES):
                    pieces[name].append(block[:, j])
            for name in STAGES:
                data.y[name] = np.concatenate(pieces[name])
                data.free[name] = data.free["shipped"]
            columns = rv.columns_from(lambda k, fold: flags(by_fold[(fold.repeat, fold.fold)][2], fold.poss), NAMES)
            models = {"the study's tail": rv.both("gtop", "small", "big"),
                      "top fifth by assignment": rv.both("atop", "small", "big"),
                      "top and bottom fifth by assignment": rv.both("atop", "abottom", "small", "big")}
            rows += rv.signed(data.fit(columns, models, stages=STAGES), season=season)
    frame = pd.DataFrame(rows)
    frame.to_csv(rv.OUT / "p5_seasons.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    table = rv.across(frame[frame.trait.isin(["gtop", "atop", "abottom", "big", "small"])],
                      ["stage", "run", "model", "trait", "end"])
    for end in ("defense", "offense"):
        part = table[(table.end == end)]
        wide = part.pivot_table(index=["run", "model", "trait"], columns="stage", values=["mean", "se", "above0"],
                                sort=False)
        wide = wide.reorder_levels([1, 0], axis=1)[[(s, k) for s in STAGES for k in ("mean", "se", "above0")]]
        print(f"\n== {end}: points per 100 with one flagged player on the floor; positive = better than rated")
        print(wide.round(3).to_string())

    # the stoppers against the average player, from probe 4's perimeter fifths
    real = pd.read_csv(rv.OUT / "p4_real_seasons.csv")
    fifths = real[(real.model == "perimeter fifths") & (real.run == "width free") & (real.end == "defense")]
    weights = {"pq1": 2 / 15, "pq2": 2 / 15, "pq4": 2 / 15, "pq5": 2 / 15, "bigflag": 1 / 3}
    print("\n== defense, perimeter fifths by assignment and the big men, against the possession-weighted average "
          "player (weights 2/15 a perimeter fifth, 1/3 the big men; the middle fifth is the fit's 0)")
    for stage in ("miss", "target_miss", "three_part"):
        wide = fifths[fifths.stage == stage].pivot(index="season", columns="trait", values="value")
        average = sum(wide[name] * weight for name, weight in weights.items())
        line = []
        for name in ("pq1", "pq2", "middle", "pq4", "pq5", "bigflag"):
            v = (0.0 - average) if name == "middle" else (wide[name] - average)
            line.append(f"{name} {v.mean():+.3f} se {v.std(ddof=1) / 3:.3f} above 0 in {(v > 0).sum()}")
        print(f"  {stage:>12}: " + " | ".join(line))
        v = wide["pq5"] - wide["bigflag"]
        print(f"  {'':>12}  top fifth minus the big men {v.mean():+.3f} se {v.std(ddof=1) / 3:.3f} above 0 in {(v > 0).sum()}")

    # who they are
    rated = wd.ratings()
    for season in (2024, 2026):
        ids, poss, table = rv.raw_tables(season)[0]
        fold = pd.read_parquet(lean.fold_file(season, 0, 0), columns=["player_id", "side", "rating_def", "rating_off",
                                                                     "prior_def"])
        fold = fold.groupby("player_id").mean(numeric_only=True)
        names = rated[rated.season == season].set_index("player_id").player_name
        z = lean.standardize(table[["assignment"]].to_numpy(float), poss)[:, 0]
        frame = pd.DataFrame({"name": names.reindex(ids).to_numpy(), "poss": poss, "assignment_z": z,
                              "guarded": table.guarded.to_numpy(), "faced": table.faced.to_numpy(),
                              "height": table.height_in.to_numpy(), "rating_def": fold.rating_def.reindex(ids).to_numpy(),
                              "prior_def": fold.prior_def.reindex(ids).to_numpy()}, index=ids)
        frame = frame[frame.poss >= 1500].sort_values("assignment_z", ascending=False)
        print(f"\n== {season}, one fold: the 12 highest and the 12 lowest regulars (1,500 or more possessions) by assignment")
        print(frame.head(12).round(2).to_string(index=False))
        print(frame.tail(12).round(2).to_string(index=False))
        print(f"  mean defensive rating: top 30 {frame.head(30).rating_def.mean():+.2f}, bottom 30 "
              f"{frame.tail(30).rating_def.mean():+.2f}, all regulars {frame.rating_def.mean():+.2f}")
    print(f"\ndone in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
