"""Question 2: how tightly the per-game pair counts pin each shot to one defender (2026-27).

For each shooter-game whose pair counts of made twos, missed twos, made threes and missed threes equal his
play-by-play counts exactly, every shot is assigned to one of the five defenders on the floor at that shot, so that
each defender's assigned counts equal his pair counts.  Over all such assignments:

    uniform     every consistent assignment equally likely
    weighted    each assignment weighted by the product over shots of a per-shot defender prior

Per-shot priors, all known before the result:
    floor5      1/5 to each defender on the floor
    timeshare   the pair's matchup seconds (whole game), normalized over the five on the floor
    stint       a stint-level split of the pair's matchup seconds (iterative proportional fitting: each stint's
                attacker and defender guarded/guarding for the stint's length, the stints summing to the pair's
                game seconds), normalized over the five on the floor

Posteriors that use the pair counts are KNOWN AFTER THE RESULT (a pair's makes and misses place the shot).
Checked on the blocked shots (the blocker) and the and-one makes (the fouler), which the play-by-play names.
Games with under 90% of attempts in the pairs are dropped (0022600036, 0022600152, 0022600171).
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import AWAY, HOME, OUT, fg_attempts, floor, games, pairs, shooting_fouls  # noqa: E402

BAD = {"0022600036", "0022600152", "0022600171"}
CATS = ["m2", "x2", "m3", "x3"]
DCOLS = [f"d{i}" for i in range(1, 6)]


def stint_table(g: pd.DataFrame) -> pd.DataFrame:
    """Seconds per lineup of ten in one game (a row's lineup holds from the row before it to the row)."""
    g = g.sort_values("action_id")
    el = (g.clock_s.shift(1) - g.clock_s).where(g.period.eq(g.period.shift(1)), 0).fillna(0).clip(lower=0)
    key = g[HOME + AWAY].astype(np.int64).astype(str).agg("-".join, axis=1)
    return pd.DataFrame({"key": key.to_numpy(), "sec": el.to_numpy()}, index=g.index), g


def ipf_prior(g_rows: pd.DataFrame, m_game: pd.DataFrame, home_id: int):
    """{(lineup key, shooter): {defender: prior}} for both offenses of one game."""
    st, g = stint_table(g_rows)
    lin = g[HOME + AWAY].astype(np.int64).to_numpy()
    keys = st.key.to_numpy()
    secs = defaultdict(float)
    lineups = {}
    for k, s, row in zip(keys, st.sec.to_numpy(), lin):
        secs[k] += s
        lineups[k] = row
    out = {}
    for off_team, mt in m_game.groupby("off_team"):
        off_is_home = off_team == home_id
        ps = mt.groupby(["off", "dfn"]).sec.sum()
        cells = []          # (stint index, s, d)
        T = []
        klist = [k for k in lineups if secs[k] > 0]
        for ti, k in enumerate(klist):
            row = lineups[k]
            offp, defp = (row[:5], row[5:]) if off_is_home else (row[5:], row[:5])
            T.append(secs[k])
            for s in offp:
                for d in defp:
                    cells.append((ti, s, d))
        if not cells:
            continue
        c = pd.DataFrame(cells, columns=["t", "s", "d"])
        c["T"] = np.array(T)[c.t]
        # target pair totals, scaled so each attacker's pair seconds equal his floor seconds
        floor_s = c.drop_duplicates(["t", "s"]).groupby("s").T.sum()
        tgt = ps.reindex(pd.MultiIndex.from_frame(c[["s", "d"]].drop_duplicates())).fillna(0) + 1.0
        tgt = tgt.groupby(level=0).transform(lambda v: v / v.sum()) * floor_s.reindex(
            tgt.index.get_level_values(0)).to_numpy()
        c = c.merge(tgt.rename("tgt").reset_index().rename(columns={"level_0": "s", "level_1": "d"}),
                    on=["s", "d"], how="left")
        w = np.ones(len(c))
        ts = c.groupby(["t", "s"]).ngroup().to_numpy()
        td = c.groupby(["t", "d"]).ngroup().to_numpy()
        sd = c.groupby(["s", "d"]).ngroup().to_numpy()
        T_ts = c.groupby(["t", "s"]).T.first().to_numpy()
        T_td = c.groupby(["t", "d"]).T.first().to_numpy()
        tgt_sd = c.groupby(["s", "d"]).tgt.first().to_numpy()
        for _ in range(60):
            w *= T_ts[ts] / np.bincount(ts, w)[ts]
            w *= T_td[td] / np.bincount(td, w)[td]
            w *= tgt_sd[sd] / np.maximum(np.bincount(sd, w)[sd], 1e-12)
        c["w"] = w
        for (t, s), part in c.groupby(["t", "s"]):
            tot = part.w.sum()
            out[(klist[t], int(s))] = dict(zip(part.d.astype(int), part.w / tot))
    return out


def marginals(allowed, quota, weight):
    """Per-shot marginal over defenders, summing over assignments that meet `quota` exactly.

    allowed: list (per shot) of defender ids; quota: {defender: count}; weight: list (per shot) of {d: w}.
    Returns (list of {d: prob}, number of consistent assignments when weights are 1, or None if none)."""
    ds = sorted(quota)
    idx = {d: i for i, d in enumerate(ds)}
    n = len(allowed)
    q0 = tuple(quota[d] for d in ds)
    memo = {}

    def suffix(i, rem):
        if i == n:
            return 1.0 if not any(rem) else 0.0
        key = (i, rem)
        if key in memo:
            return memo[key]
        tot = 0.0
        for d in allowed[i]:
            j = idx.get(d)
            if j is None or rem[j] == 0:
                continue
            r = list(rem)
            r[j] -= 1
            tot += weight[i][d] * suffix(i + 1, tuple(r))
        memo[key] = tot
        return tot

    Z = suffix(0, q0)
    if Z == 0:
        return None
    prefix = {q0: 1.0}
    out = []
    for i in range(n):
        marg = defaultdict(float)
        nxt = defaultdict(float)
        for rem, pw in prefix.items():
            for d in allowed[i]:
                j = idx.get(d)
                if j is None or rem[j] == 0:
                    continue
                r = list(rem)
                r[j] -= 1
                r = tuple(r)
                v = pw * weight[i][d]
                s = suffix(i + 1, r)
                if s > 0:
                    marg[d] += v * s
                    nxt[r] += v
        out.append({d: v / Z for d, v in marg.items()})
        prefix = nxt
    return out


def main():
    m = pairs()
    m = m[~m.game_id.isin(BAD)]
    shots = fg_attempts()
    shots = shots[shots.game_id.isin(set(m.game_id))].copy()
    sf = shooting_fouls()
    andone = sf[sf.and_one][["game_id", "shooter", "fouler", "action_id"]]
    shots["cat"] = np.where(shots.shot_value == 3, np.where(shots.made == 1, "m3", "x3"),
                            np.where(shots.made == 1, "m2", "x2"))
    m = m.assign(m2=m.fg2m, x2=m.fg2a - m.fg2m, m3=m.fg3m, x3=m.fg3a - m.fg3m)
    f = floor()
    f = f[f.game_id.isin(set(m.game_id))]
    # and-one: the made shot just before the foul by the same shooter
    shots = shots.sort_values(["game_id", "action_id"]).reset_index(drop=True)
    shots["fouler"] = 0
    for r in andone.itertuples():
        cand = shots[(shots.game_id == r.game_id) & (shots.shooter == r.shooter) & (shots.made == 1) &
                     (shots.action_id < r.action_id)]
        if len(cand):
            shots.loc[cand.index[-1], "fouler"] = r.fouler
    rows = []
    n_sg = n_sg_exact = 0
    for gid, gs in shots.groupby("game_id"):
        mg = m[m.game_id == gid]
        g_rows = f[f.game_id == gid]
        home_id = int(g_rows.home_id.iloc[0])
        prior = ipf_prior(g_rows, mg, home_id)
        lin_key = g_rows.set_index("action_id")[HOME + AWAY].astype(np.int64).astype(str).agg("-".join, axis=1)
        for shooter, ss in gs.groupby("shooter"):
            n_sg += 1
            ms = mg[mg.off == shooter].set_index("dfn")
            pb = ss.cat.value_counts()
            exact = all(int(ms[c].sum()) == int(pb.get(c, 0)) for c in CATS)
            sec = ms.sec
            for cat, sc in ss.groupby("cat"):
                allowed = [list(map(int, r)) for r in sc[DCOLS].to_numpy()]
                ts_w, st_w, u_w = [], [], []
                for a, aid in zip(allowed, sc.action_id):
                    tw = {d: float(sec.get(d, 0.0)) + 1.0 for d in a}
                    z = sum(tw.values())
                    ts_w.append({d: v / z for d, v in tw.items()})
                    pr = prior.get((lin_key.get(aid), int(shooter)))
                    if pr is None:
                        pr = {d: 0.2 for d in a}
                    st_w.append({d: pr.get(d, 1e-6) for d in a})
                    u_w.append({d: 1.0 for d in a})
                res = {}
                if exact:
                    quota = {int(d): int(v) for d, v in ms[cat].items() if v > 0}
                    for name, w in [("cnt_uniform", u_w), ("cnt_timeshare", ts_w), ("cnt_stint", st_w)]:
                        res[name] = marginals(allowed, quota, w)
                for k, (aid, a) in enumerate(zip(sc.action_id, allowed)):
                    row = dict(game_id=gid, shooter=int(shooter), action_id=int(aid), cat=cat, exact=exact,
                               shot_dist=float(sc.shot_dist.iloc[k]), blocker=int(sc.blocker.iloc[k]),
                               fouler=int(sc.fouler.iloc[k]), n_cat=len(sc))
                    for name, w in [("floor5", u_w), ("timeshare", ts_w), ("stint", st_w)]:
                        p = w[k]
                        z = sum(p.values())
                        row[name] = {d: v / z for d, v in p.items()}
                    for name in ["cnt_uniform", "cnt_timeshare", "cnt_stint"]:
                        row[name] = res[name][k] if exact and res.get(name) is not None else None
                    row["feasible"] = exact and res.get("cnt_uniform") is not None
                    row["defs"] = a
                    rows.append(row)
            n_sg_exact += exact
    print(f"shooter-games {n_sg}, exact on all four counts {n_sg_exact} ({n_sg_exact / n_sg:.3f})")
    df = pd.DataFrame(rows)
    df.to_pickle(OUT / "q2_marginals.pkl")
    print("saved", len(df), "shots")


if __name__ == "__main__":
    main()
