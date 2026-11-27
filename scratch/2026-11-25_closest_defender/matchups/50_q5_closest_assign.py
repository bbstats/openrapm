"""Question 5 input: place each shot with the per-game CLOSEST-defender counts (LeagueDashPtDefend per date: each
defender's made and missed twos and threes as the closest defender), against placing it with the matchup pair counts.

The closest counts are per defender across all the shooters he faced, so the exact count of assignments is out of
reach; the marginals are approximated by iterative proportional fitting (each shot's row sums to 1 over the five on
the floor, each defender's column per kind of shot sums to his count).  The approximation is checked first on the
matchup pair-count problem, where q2_marginals.pkl holds the exact marginals.

Both posteriors are KNOWN AFTER THE RESULT (they use makes and misses).  Checked on blocked shots and and-one makes.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import DL, OUT, R  # noqa: E402

pd.set_option("display.width", 250)
BAD = {"0022600036", "0022600152", "0022600171"}
CATS = ["m2", "x2", "m3", "x3"]


def ipf(allowed, quota, prior=None, iters=300):
    """allowed: list of defender lists per shot; quota: {d: count}; returns list of {d: prob}."""
    ds = sorted({d for a in allowed for d in a})
    j = {d: k for k, d in enumerate(ds)}
    n = len(allowed)
    A = np.zeros((n, len(ds)))
    for i, a in enumerate(allowed):
        for d in a:
            A[i, j[d]] = 1.0 if prior is None else prior[i].get(d, 1e-6)
    q = np.array([quota.get(d, 0) for d in ds], dtype=float)
    A[:, q == 0] = 0
    if (A.sum(axis=1) == 0).any() or (A.sum(axis=0)[q > 0] == 0).any():
        return None
    for _ in range(iters):
        A /= A.sum(axis=1, keepdims=True)
        cs = A.sum(axis=0)
        scale = np.where(cs > 0, q / np.maximum(cs, 1e-12), 0)
        A *= scale
    A /= A.sum(axis=1, keepdims=True)
    return [{d: A[i, j[d]] for d in a if A[i, j[d]] > 0} for i, a in enumerate(allowed)]


def check_approx():
    df = pd.read_pickle(OUT / "q2_marginals.pkl")
    df = df[df.feasible]
    gaps, tops_e, tops_a = [], [], []
    for (gid, sh, cat), g in list(df.groupby(["game_id", "shooter", "cat"]))[:6000]:
        ex = list(g.cnt_uniform)
        quota = {}
        for p in ex:
            for d, v in p.items():
                quota[d] = quota.get(d, 0) + v
        quota = {d: int(round(v)) for d, v in quota.items()}
        ap = ipf(list(g.defs), quota)
        if ap is None:
            continue
        for e, a in zip(ex, ap):
            gaps.append(max(abs(e.get(d, 0) - a.get(d, 0)) for d in set(e) | set(a)))
            tops_e.append(max(e.values()))
            tops_a.append(max(a.values()))
    print(f"IPF against exact marginals (pair counts): shots {len(gaps)}, mean largest gap {np.mean(gaps):.3f}, "
          f"mean top prob exact {np.mean(tops_e):.3f} vs IPF {np.mean(tops_a):.3f}")


def main():
    check_approx()
    df = pd.read_pickle(OUT / "q2_marginals.pkl")
    gl = pd.read_parquet(R / "gamelog/2027_RS.parquet")
    gl["game_id"] = gl.GAME_ID.astype(str).str.zfill(10)
    gl["date"] = pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")
    dates = sorted({p.name.split("__")[0] for p in (DL / "defend_date").glob("*.parquet")})
    pg = gl[["PLAYER_ID", "date", "game_id", "TEAM_ID"]].rename(columns={"PLAYER_ID": "pid", "TEAM_ID": "team"})
    q = []
    for date in dates:
        t2 = pd.read_parquet(DL / f"defend_date/{date}__2_Pointers.parquet")[["CLOSE_DEF_PERSON_ID", "FG2M", "FG2A"]]
        t3 = pd.read_parquet(DL / f"defend_date/{date}__3_Pointers.parquet")[["CLOSE_DEF_PERSON_ID", "FG3M", "FG3A"]]
        x = t2.merge(t3, on="CLOSE_DEF_PERSON_ID", how="outer").fillna(0).rename(columns={"CLOSE_DEF_PERSON_ID": "pid"})
        x["date"] = date
        q.append(x)
    q = pd.concat(q).merge(pg, on=["pid", "date"], how="left")
    q = q.assign(m2=q.FG2M, x2=q.FG2A - q.FG2M, m3=q.FG3M, x3=q.FG3A - q.FG3M)
    games = set(q.game_id.dropna()) - BAD
    d = df[df.game_id.isin(games)].copy()
    print("shots on the 13 dates:", len(d))
    # team-game sums check
    d["def_team_key"] = d.game_id + "_" + d.defs.map(lambda a: str(sorted(a)[0]))
    rows = []
    n_ok = n_all = 0
    for gid, g in d.groupby("game_id"):
        qg = q[q.game_id == gid].set_index("pid")
        # split shots by the defending team: the team of the first listed defender
        team_of = qg.team.to_dict()
        g = g.assign(dteam=g.defs.map(lambda a: next((team_of[p] for p in a if p in team_of), 0)))
        for dteam, gt in g.groupby("dteam"):
            qt = qg[qg.team == dteam]
            for cat, gc in gt.groupby("cat"):
                n_all += len(gc)
                quota = {int(p): int(v) for p, v in qt[cat].items() if v > 0}
                if sum(quota.values()) != len(gc):
                    continue
                post = ipf(list(gc.defs), quota)
                if post is None:
                    continue
                n_ok += len(gc)
                for (_, r), p in zip(gc.iterrows(), post):
                    rows.append(dict(game_id=gid, action_id=r.action_id, cat=cat, shot_dist=r.shot_dist,
                                     blocker=r.blocker, fouler=r.fouler, defs=r.defs, closest=p,
                                     charged=r.cnt_uniform if r.feasible else None, stint=r.stint))
    print(f"shots whose team-game counts match the closest-defender counts exactly: {n_ok} of {n_all} "
          f"({n_ok / n_all:.3f})")
    c = pd.DataFrame(rows)
    c["band"] = np.where(c.cat.str.endswith("3"), "three", np.where(c.shot_dist <= 6, "0-6 ft",
                         np.where(c.shot_dist <= 10, "6-10 ft", "11+ ft two")))
    c.to_pickle(OUT / "q5_closest_marginals.pkl")
    c["top_closest"] = c.closest.map(lambda p: max(p.values()))
    both = c.dropna(subset=["charged"]).copy()
    both["top_charged"] = both.charged.map(lambda p: max(p.values()))
    both["agree"] = [max(a, key=a.get) == max(b, key=b.get) for a, b in zip(both.closest, both.charged)]
    both["overlap"] = [sum(min(a.get(k, 0), b.get(k, 0)) for k in set(a) | set(b)) for a, b in
                       zip(both.closest, both.charged)]
    print("\nSHARPNESS AND AGREEMENT (shots with both posteriors)")
    print(both.groupby("band").agg(n=("cat", "size"), top_closest=("top_closest", "mean"),
                                   top_charged=("top_charged", "mean"), same_top=("agree", "mean"),
                                   overlap=("overlap", "mean")).round(3).to_string())
    print("all:", len(both), both[["top_closest", "top_charged", "agree", "overlap"]].mean().round(3).to_dict())

    def truth(frame, col, label):
        out = {}
        for s in ["stint", "charged", "closest"]:
            f = frame.dropna(subset=[s])
            p = np.array([pr.get(t, 0.0) for pr, t in zip(f[s], f[col])])
            top = np.array([max(pr, key=pr.get) == t for pr, t in zip(f[s], f[col])])
            out[s] = dict(n=len(f), mean_p=p.mean(), se=p.std() / np.sqrt(len(f)), top1=top.mean(),
                          p_zero=(p < 0.01).mean())
        t = pd.DataFrame(out).T
        print(f"\n{label}")
        print(t.round(3).to_string())
        return t

    bl = both[(both.blocker > 0)]
    bl = bl[[b in a for a, b in zip(bl.defs, bl.blocker)]]
    t1 = truth(bl, "blocker", f"BLOCKED SHOTS: probability on the blocker (n {len(bl)})")
    ao = both[both.fouler > 0]
    ao = ao[[b in a for a, b in zip(ao.defs, ao.fouler)]]
    t2 = truth(ao, "fouler", f"AND-ONE MAKES: probability on the fouler (n {len(ao)})")
    for band, g in bl.groupby("band"):
        if len(g) >= 60:
            truth(g, "blocker", f"  blocked, {band}")
    pd.concat({"blocked": t1, "andone": t2}).to_csv(OUT / "q5_truth_closest_vs_charged.csv")


if __name__ == "__main__":
    main()
