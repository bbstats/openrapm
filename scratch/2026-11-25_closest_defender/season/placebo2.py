"""A second placebo and the make gains by shot value, 2014-15, after season_run.py 2015.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/placebo2.py

The placebo of the season run moves a shooter's counts to another quarter of the SAME game, so it keeps what the
counts say about that shooter in that game.  Here each shooter-quarter's counts are given instead to a shooter-quarter
of ANOTHER date with the same numbers of twos and threes, so the counts stay feasible but describe someone else.
Then the make-model layer on the logged attempts: all, twos, threes.

writes out/2015_placebo2_make.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import BANDS, CACHE, Groups  # noqa: E402
from make import base_logit, chances_inputs, distance_inputs, inter, layer  # noqa: E402
from season_run import load_mat, season_set, shift_quarters  # noqa: E402


def shuffle_across_dates(day, sv, rng):
    g = day.groupby(["qkey", "shooter"]).value.agg(n2=lambda v: (v == 2).sum(), n3=lambda v: (v == 3).sum())
    g = g.reset_index()
    g["date"] = g.qkey.str.split("|").str[0]
    src = {}
    for _, grp in g.groupby(["n2", "n3"]):
        keys = list(zip(grp.qkey, grp.shooter))
        dates = grp.date.to_numpy()
        perm = rng.permutation(len(keys))
        # a few passes to move any self-date pairing elsewhere
        for _ in range(3):
            same = np.where(dates == dates[perm])[0]
            if len(same) == 0 or len(keys) < 3:
                break
            perm[same] = perm[rng.permutation(same)] if len(same) > 1 else perm[same]
        for a, b in zip(keys, [keys[p] for p in perm]):
            src[b] = a                     # the counts of b go to a
    svi = sv.set_index(["qkey", "player"])
    rows = []
    for (bq, bp), (aq, ap) in src.items():
        if (bq, bp) in svi.index:
            r = svi.loc[[(bq, bp)]].reset_index()
            r["qkey"], r["player"] = aq, ap
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    day, sv, de, dates, _ = season_set(2015)
    tag = f"2015_{len(dates)}d"
    rng = np.random.default_rng(23)
    path = CACHE / f"{tag}_em_Q_placebo_dates.parquet"
    P = load_mat(CACHE / f"{tag}_em_P.parquet")
    if not path.exists():
        svs = shuffle_across_dates(day, sv, rng)
        Q = Groups(day, svs).place(P)[0]
        pd.DataFrame(Q, columns=[f"q{i}" for i in range(Q.shape[1])]).to_parquet(path, index=False)
    Qd = load_mat(path)
    off = base_logit(None, day)
    lg = day.in_log.to_numpy()
    truth = day.band.to_numpy()
    oh = np.zeros((len(day), 4))
    oh[np.arange(len(day))[lg], truth[lg]] = 1
    parts = []
    for NR, label in [(True, "with the no-range column"), (False, "four ranges only")]:
        Pc = chances_inputs(P, day, no_range=NR)

        def ci(Q):
            return chances_inputs(Q, day, no_range=NR)
        sets = {"play-by-play only": Pc,
                "+ recovered range chances, truth-free prior": np.column_stack(
                    [Pc, ci(load_mat(CACHE / f"{tag}_em_Q.parquet"))]),
                "+ recovered range chances, prior trained on the 2014-15 log, other games": np.column_stack(
                    [Pc, ci(load_mat(CACHE / f"{tag}_ownlog_Q.parquet"))]),
                "PLACEBO counts moved to another quarter of the same game": np.column_stack(
                    [Pc, ci(load_mat(CACHE / f"{tag}_em_Q_placebo.parquet"))]),
                "PLACEBO counts from another date's shooter-quarter": np.column_stack([Pc, ci(Qd)]),
                "true range": np.column_stack([Pc, inter(oh[:, :3], day)]),
                "true distance": np.column_stack([Pc, distance_inputs(day.def_dist.fillna(0), day)])}
        for nm, m in [("all logged", lg), ("twos", lg & (day.value == 2).to_numpy()),
                      ("threes", lg & (day.value == 3).to_numpy())]:
            t, per = layer(day[m].reset_index(drop=True), off[m], {k: v[m] for k, v in sets.items()})
            parts.append(t.assign(subset=nm, chances=label))
            if not NR and nm == "all logged":
                pr = day.loc[m, ["game_id", "action_number", "shooter", "value", "made", "spot", "date"]] \
                    .reset_index(drop=True)
                for k, v in per.items():
                    if k.startswith("pred::"):
                        pr[k[6:]] = v
                pr.to_parquet(CACHE / f"{tag}_make_preds_logged_four.parquet", index=False)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(HERE / "out" / "2015_placebo2_make.csv", index=False)
    print(out[["chances", "subset", "inputs", "shots", "log_loss", "gain", "gain_se_by_game", "share_of_true_distance_gain"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
