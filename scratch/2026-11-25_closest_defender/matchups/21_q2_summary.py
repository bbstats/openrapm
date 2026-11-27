"""Question 2 tables from q2_marginals.pkl: how sharp each scheme is, and how right on the shots whose defender the
play-by-play names (blocked shots: the blocker; and-one makes: the fouler)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT  # noqa: E402

pd.set_option("display.width", 250)
df = pd.read_pickle(OUT / "q2_marginals.pkl")
SCHEMES = ["floor5", "timeshare", "stint", "cnt_uniform", "cnt_timeshare", "cnt_stint"]
print("shots", len(df), "in exact shooter-games", df.exact.sum(), "feasible", df.feasible.sum())
print("exact but infeasible (a charged defender not on the floor at the shots):",
      (df.exact & ~df.feasible).sum())
d = df[df.feasible].copy()
d["band"] = np.where(d.cat.str.endswith("3"), "three", np.where(d.shot_dist <= 6, "0-6 ft",
                     np.where(d.shot_dist <= 10, "6-10 ft", "11+ ft two")))
d["result"] = np.where(d.cat.str.startswith("m"), "make", "miss")
for s in SCHEMES:
    d[s + "_max"] = d[s].map(lambda p: max(p.values()))
    d[s + "_ent"] = d[s].map(lambda p: -sum(v * np.log(v) for v in p.values() if v > 0))
# algebra check: whole-game time shares do not change the count posterior
diff = [max(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) for a, b in zip(d.cnt_uniform, d.cnt_timeshare)]
print("largest gap between count-uniform and count-timeshare marginals:", max(diff))


def summary(frame):
    out = {"shots": len(frame)}
    for s in SCHEMES:
        out[s + " top prob"] = frame[s + "_max"].mean()
    out["forced, counts"] = (frame["cnt_uniform_max"] > 0.999).mean()
    out["forced, counts+stint >=0.9"] = (frame["cnt_stint_max"] > 0.9).mean()
    return pd.Series(out)


t = pd.concat({"all": summary(d)} | {b: summary(g) for b, g in d.groupby("band")} |
              {r: summary(g) for r, g in d.groupby("result")}, axis=1).T
print("\nSHARPNESS: mean probability of the most likely defender, feasible shots")
print(t.round(3).to_string())
t.to_csv(OUT / "q2_sharpness.csv")


def check(frame, truth_col, label):
    rows = {}
    n = len(frame)
    for s in SCHEMES:
        p = np.array([pr.get(t, 0.0) for pr, t in zip(frame[s], frame[truth_col])])
        top = np.array([max(pr, key=pr.get) == t for pr, t in zip(frame[s], frame[truth_col])])
        rows[s] = dict(n=n, mean_p_truth=p.mean(), se=p.std() / np.sqrt(n), top1=top.mean(),
                       top1_se=np.sqrt(top.mean() * (1 - top.mean()) / n),
                       log_score=np.mean(np.log(np.clip(p, 1e-4, 1))))
    out = pd.DataFrame(rows).T
    print(f"\n{label}")
    print(out.round(3).to_string())
    return out


blk = d[d.blocker > 0]
blk = blk[[b in a for a, b in zip(blk.defs, blk.blocker)]]
c1 = check(blk, "blocker", f"BLOCKED SHOTS: is the blocker the defender? (n {len(blk)})")
for band, g in blk.groupby("band"):
    if len(g) > 100:
        check(g, "blocker", f"  blocked {band}")
ao = d[d.fouler > 0]
ao = ao[[b in a for a, b in zip(ao.defs, ao.fouler)]]
c2 = check(ao, "fouler", f"AND-ONE MAKES: is the fouler the defender? (n {len(ao)})")
pd.concat({"blocked": c1, "andone": c2}).to_csv(OUT / "q2_truth_check.csv")

# placebo: give each shot's count posterior to a random other shot of the same category and shooter-game?
# simpler: shuffle the truth among the five on the floor
rng = np.random.default_rng(0)
fake = blk.copy()
fake["blocker"] = [a[rng.integers(5)] for a in fake.defs]
check(fake, "blocker", "PLACEBO: a random defender on the floor in place of the blocker")
