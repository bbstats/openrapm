"""Question 1, attacked: is the 69% (blocks) / 79% (fouls) a match error?  Strict-match subsets, and whether the logged
defender or the blocker is the shooter's height-rank counterpart (the man most likely assigned to him).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q1b_attack.py
"""
import numpy as np
import pandas as pd

from common import O, D, bio, joined

j = joined()
ok = j[j.ok].copy()
ok["dist_gap"] = (ok.log_dist - ok.shot_dist).abs()
ok["clock_gap"] = ok.log_clock - ok.clock_s
b = bio()


def counterpart(df):
    """The defender whose height rank among his five equals the shooter's rank among his five."""
    oh = np.stack([df[c].map(b.height).fillna(78).to_numpy() for c in O], 1)
    dh = np.stack([df[c].map(b.height).fillna(78).to_numpy() for c in D], 1)
    ids = df[D].to_numpy()
    sh = df.shooter.map(b.height).fillna(78).to_numpy()
    s_rank = (oh < sh[:, None]).sum(1) + 0.5 * ((oh == sh[:, None]).sum(1) - 1)
    d_rank = dh.argsort(1).argsort(1)
    pick = np.abs(d_rank - s_rank[:, None]).argmin(1)
    return ids[np.arange(len(df)), pick]


ok["counterpart"] = counterpart(ok)
print(f"all ok shots: the height-rank counterpart is the closest defender {np.mean(ok.counterpart == ok.def_id):.4f}")
for who, label in [("blocker_id", "blocked"), ("fouler_id", "made + shooting foul")]:
    s = ok[ok[who] > 0].copy()
    s["hit"] = s[who] == s.def_id
    print(f"\n== {label}: n {len(s)}, hit {s.hit.mean():.4f}")
    for name, m in [("distance within 2 ft and clock gap 1-3 s", (s.dist_gap <= 2) & s.clock_gap.between(1, 3)),
                    ("distance within 1 ft and clock gap 1.5-2.5 s", (s.dist_gap <= 1) & s.clock_gap.between(1.5, 2.5)),
                    ("distance gap over 4 ft", s.dist_gap > 4)]:
        print(f"  {name}: n {m.sum()}, hit {s[m].hit.mean():.4f} "
              f"(se {np.sqrt(s[m].hit.mean() * (1 - s[m].hit.mean()) / m.sum()):.4f})")
    miss = s[~s.hit]
    print(f"  named man is the shooter's height-rank counterpart: when he is the closest {np.mean(s[s.hit][who] == s[s.hit].counterpart):.3f}, "
          f"when not {np.mean(miss[who] == miss.counterpart):.3f}; the logged defender is the counterpart when not "
          f"{np.mean(miss.def_id == miss.counterpart):.3f}")
    # was the logged defender a frequent closest defender of this shooter elsewhere in the season?
print("\nblocked shots by the log's shot distance (in place of the play-by-play's):")
s = ok[ok.blocker_id > 0].assign(hit=lambda d: d.blocker_id == d.def_id)
print(s.groupby(pd.cut(s.log_dist, [-1, 3, 6, 10, 16, 23.7, 100], right=False), observed=True).hit.agg(["size", "mean"]).round(3).to_string())
