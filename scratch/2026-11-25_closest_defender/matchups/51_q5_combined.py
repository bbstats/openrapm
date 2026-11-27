"""Question 5: the two sets of counts together.  Prior per shot = the matchup pair-count posterior blended with the
stint prior (weight a on the pair counts), then fitted by iterative proportional fitting to each defender's
closest-defender counts in that team-game.  KNOWN AFTER THE RESULT.  Checked on blocked shots and and-one makes;
the blend weight is read on blocked shots of odd-numbered games and reported on even-numbered games."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT  # noqa: E402

pd.set_option("display.width", 250)
sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
from importlib import import_module  # noqa: E402

ipf = import_module("50_q5_closest_assign").ipf
c = pd.read_pickle(OUT / "q5_closest_marginals.pkl")
c = c.dropna(subset=["charged"]).reset_index(drop=True)
# rebuild each defender's closest quota per (game, defending five's team, cat) from the closest marginals
c["dkey"] = c.defs.map(lambda a: min(a))  # not a team key; quotas are rebuilt from column sums below


def combined(a):
    out = [None] * len(c)
    for (gid, cat), g in c.groupby(["game_id", "cat"]):
        # merge shots whose defender sets overlap (same defending team)
        teams = []
        for i, defs in zip(g.index, g.defs):
            s = set(defs)
            hit = [t for t in teams if t[0] & s]
            if hit:
                t0 = hit[0]
                for t in hit[1:]:
                    t0[0].update(t[0])
                    t0[1].extend(t[1])
                    teams.remove(t)
                t0[0].update(s)
                t0[1].append(i)
            else:
                teams.append([s, [i]])
        for _, idx in teams:
            quota = {}
            for i in idx:
                for d, v in c.at[i, "closest"].items():
                    quota[d] = quota.get(d, 0) + v
            quota = {d: int(round(v)) for d, v in quota.items() if round(v) > 0}
            prior = []
            for i in idx:
                ch, st = c.at[i, "charged"], c.at[i, "stint"]
                prior.append({d: a * ch.get(d, 0) + (1 - a) * st.get(d, 0) + 1e-4 for d in c.at[i, "defs"]})
            post = ipf([c.at[i, "defs"] for i in idx], quota, prior)
            if post is None:
                continue
            for i, p in zip(idx, post):
                out[i] = p
    return out


def score(frame, col, post):
    f = frame[[p is not None for p in post[frame.index]]]
    p = np.array([post[i].get(t, 0.0) for i, t in zip(f.index, f[col])])
    top = np.array([max(post[i], key=post[i].get) == t for i, t in zip(f.index, f[col])])
    return dict(n=len(f), mean_p=p.mean(), se=p.std() / np.sqrt(max(len(f), 1)), top1=top.mean(),
                log=np.mean(np.log(np.clip(p, 1e-3, 1))))


bl = c[(c.blocker > 0) & np.array([b in a for a, b in zip(c.defs, c.blocker)])]
ao = c[(c.fouler > 0) & np.array([b in a for a, b in zip(c.defs, c.fouler)])]
odd = c.game_id.str[-1].astype(int) % 2 == 1
rows = []
posts = {}
for a in [0.0, 0.5, 0.8, 0.95]:
    post = pd.Series(combined(a))
    posts[a] = post
    rows.append(dict(a=a, **{f"blk_odd_{k}": v for k, v in score(bl[odd[bl.index]], "blocker", post).items()},
                     **{f"blk_even_{k}": v for k, v in score(bl[~odd[bl.index]], "blocker", post).items()},
                     **{f"andone_{k}": v for k, v in score(ao, "fouler", post).items()},
                     top_prob=np.mean([max(p.values()) for p in post if p is not None])))
t = pd.DataFrame(rows)
print(t.round(3).T.to_string())
t.to_csv(OUT / "q5_combined.csv", index=False)
best = t.loc[t.blk_odd_log.idxmax(), "a"]
print("blend chosen on odd games by log score:", best)
post = posts[best]
c["band"] = c["band"]
c["top"] = [max(p.values()) if p is not None else np.nan for p in post]
print(c.groupby("band").top.mean().round(3).to_string())
