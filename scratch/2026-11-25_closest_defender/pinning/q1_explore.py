"""Question 1, the disagreement looked at closer: band totals, the best single cut for each edge, and a lower bound on
the shots whose served closest defender differs from the log's.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q1_explore.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from q1_agree import BANDS, load  # noqa: E402


def main():
    shots, sh, de, dates = load()
    cov = shots.groupby(["date", "shooter"]).in_log.agg(["sum", "size"])
    full = cov[cov["sum"] == cov["size"]].index
    lg = shots[shots.in_log].set_index(["date", "shooter"])
    lg = lg[lg.index.isin(full)].reset_index()
    sv = sh[sh.kind.isin(BANDS)].rename(columns={"player": "shooter"})
    sv = sv.merge(pd.DataFrame(list(full), columns=["date", "shooter"]), on=["date", "shooter"])
    print(f"dates {len(dates)}; shots {len(lg)} in {len(full)} shooter-games fully in the log")
    tot = sv.groupby("kind")[["FG2A", "FG3A", "FG2M", "FG3M"]].sum().reindex(BANDS)
    tot["served_share"] = (tot.FG2A + tot.FG3A) / (tot.FG2A + tot.FG3A).sum()
    lg["band"] = np.array(BANDS)[np.searchsorted([2, 4, 6], lg.def_dist.to_numpy(), side="right")]
    lt = lg.groupby("band").agg(log_fga=("made", "size"), log_fgm=("made", "sum")).reindex(BANDS)
    lt["log_share"] = lt.log_fga / lt.log_fga.sum()
    print(pd.concat([tot, lt], axis=1).to_string())
    # the cut on the log's distance that reproduces the served share below each edge
    d = np.sort(lg.def_dist.to_numpy())
    cum = np.cumsum(tot.served_share.values)[:3]
    print("log distance at the served cumulative shares (edges 2, 4, 6):",
          [round(float(np.quantile(d, c)), 2) for c in cum])
    # per shooter-game: when served and log disagree, which way?  joint table of served-minus-log per band
    lg["k"] = np.where(lg.value == 3, "3", "2")
    t = lg.groupby(["date", "shooter", "band"]).size().unstack(fill_value=0).reindex(columns=BANDS, fill_value=0)
    s = sv.assign(n=sv.FG2A + sv.FG3A).pivot_table(index=["date", "shooter"], columns="kind", values="n",
                                                  fill_value=0).reindex(index=t.index, columns=BANDS, fill_value=0)
    diff = s - t
    print("served minus log per band, mean over shooter-games:", diff.mean().round(3).to_dict())
    print("share of shooter-games with each band's count off:", (diff != 0).mean().round(3).to_dict())
    # correlation of served and log counts per band
    for b in BANDS:
        print(f"  {b}: corr {np.corrcoef(s[b], t[b])[0, 1]:.3f}")
    # defender: lower bound on disagreement
    dov = de[de.cat == "overall"]
    lgd = shots[shots.in_log].groupby(["date", "def_id"]).size().rename("n").reset_index()
    md = lgd.merge(dov.rename(columns={"player": "def_id"}), on=["date", "def_id"], how="left").fillna(0)
    excess = np.clip(md.n - md.dfga, 0, None).sum()
    print(f"logged shots {md.n.sum()}; at least {excess} ({excess / md.n.sum():.3f}) have a served closest defender "
          f"other than the log's (log count above the served count)")
    # per category for defenders whose served count is wholly from logged shooters is not knowable; per game, the
    # log's defender count is at most the served count
    for cat, mask in [("three", lambda x: x.value == 3), ("two", lambda x: x.value == 2)]:
        sub = shots[shots.in_log & mask(shots)]
        lgc = sub.groupby(["date", "def_id"]).size().rename("n").reset_index()
        dc = de[de.cat == cat].rename(columns={"player": "def_id"})
        mc = lgc.merge(dc, on=["date", "def_id"], how="left").fillna(0)
        ex = np.clip(mc.n - mc.dfga, 0, None).sum()
        print(f"  {cat}: logged {mc.n.sum()}, at least {ex} ({ex / mc.n.sum():.3f}) differ")


if __name__ == "__main__":
    main()
