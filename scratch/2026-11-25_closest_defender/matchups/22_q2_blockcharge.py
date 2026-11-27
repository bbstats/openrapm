"""Is a blocked shot / an and-one make charged (as the pair's attempt) to the blocker / fouler?  Exact read from the
count posterior: probability 0 means the blocker's pair has no charged attempt of that kind that could be this shot."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, pairs  # noqa: E402

df = pd.read_pickle(OUT / "q2_marginals.pkl")
d = df[df.feasible].copy()
d["band"] = np.where(d.cat.str.endswith("3"), "three", np.where(d.shot_dist <= 6, "0-6 ft",
                     np.where(d.shot_dist <= 10, "6-10 ft", "11+ ft two")))
m = pairs()
g = m.groupby(["game_id", "off"])
m["tshare"] = m.sec / g.sec.transform("sum")
m["trank"] = g.sec.rank(ascending=False, method="first")
ts = m.set_index(["game_id", "off", "dfn"])[["tshare", "trank"]]
rows = []
for label, col in [("blocked shots, blocker", "blocker"), ("and-one makes, fouler", "fouler")]:
    x = d[d[col] > 0]
    x = x[[b in a for a, b in zip(x.defs, x[col])]].copy()
    x["p"] = [pr.get(t, 0.0) for pr, t in zip(x.cnt_uniform, x[col])]
    x["top"] = x.cnt_uniform.map(lambda p: max(p.values()))
    key = pd.MultiIndex.from_arrays([x.game_id, x.shooter, x[col]])
    x["tshare"] = ts.tshare.reindex(key).to_numpy()
    x["trank"] = ts.trank.reindex(key).to_numpy()
    for band, part in [("all", x)] + list(x.groupby("band")):
        n = len(part)
        z = (part.p == 0).mean()
        rows.append(dict(what=label, band=band, n=n, share_not_charged=z, se=np.sqrt(z * (1 - z) / n),
                         mean_p_given_charged=part.p[part.p > 0].mean(),
                         mean_top_prob_same_shots=part.top.mean(),
                         tshare_if_charged=part.tshare[part.p > 0].mean(),
                         tshare_if_not=part.tshare[part.p == 0].mean(),
                         top_time_if_charged=(part.trank[part.p > 0] == 1).mean(),
                         top_time_if_not=(part.trank[part.p == 0] == 1).mean()))
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.round(3).to_string(index=False))
t.to_csv(OUT / "q2_block_charge.csv", index=False)
