"""Where the placement is weakest: by how the possession reached the shot (the pipeline's context: transition,
putback, half court by shot clock) and by how much the shooter was switched onto (the pairs' switchesOn)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/src")
sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, pairs  # noqa: E402
from openrapm.data.config import load_config  # noqa: E402
from openrapm.data.creation_counts import season_shots  # noqa: E402

pd.set_option("display.width", 250)
shots, _ = season_shots(2027, load_config())
shots["game_id"] = shots.game_id.astype(str).str.zfill(10)
q = pd.read_pickle(OUT / "q2_marginals.pkl")
fl = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/shared/floor_2027_RS.parquet",
                     columns=["game_id", "action_id", "action_number"])
q = q.merge(fl, on=["game_id", "action_id"], how="left")
q = q.merge(shots[["game_id", "action_number", "context", "spot"]], on=["game_id", "action_number"], how="left")
print("shots with a context:", q.context.notna().mean().round(3))
m = pairs()
sw = m.groupby(["game_id", "off"]).agg(sw=("switchesOn", "sum"), sec=("sec", "sum")).reset_index()
q = q.merge(sw.rename(columns={"off": "shooter"}), on=["game_id", "shooter"], how="left")
q["sw_rate"] = q.sw / (q.sec / 60)
q["sw_bin"] = pd.qcut(q.sw_rate.rank(method="first"), 3, labels=["few switches", "middle", "many switches"])
d = q[q.feasible].copy()
for s in ["timeshare", "stint", "cnt_uniform"]:
    d[s + "_top"] = d[s].map(lambda p: max(p.values()))


def truth(frame, col):
    f = frame[(frame[col] > 0) & np.array([b in a for a, b in zip(frame.defs, frame[col])])]
    if len(f) == 0:
        return np.nan, np.nan, 0
    p = np.array([pr.get(t, 0.0) for pr, t in zip(f.cnt_uniform, f[col])])
    ps = np.array([pr.get(t, 0.0) for pr, t in zip(f.stint, f[col])])
    return p.mean(), ps.mean(), len(f)


rows = []
for by in ["context", "spot", "sw_bin"]:
    for k, g in d.groupby(by, observed=True):
        pb, pbs, nb = truth(g, "blocker")
        rows.append(dict(split=by, value=k, shots=len(g), top_timeshare=g.timeshare_top.mean(),
                         top_stint=g.stint_top.mean(), top_counts=g.cnt_uniform_top.mean(),
                         forced=(g.cnt_uniform_top > 0.999).mean(), blocks=nb, p_blocker_counts=pb,
                         p_blocker_stint=pbs))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
t.to_csv(OUT / "q5_weak_spots.csv", index=False)
