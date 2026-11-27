"""Question 4 attack: is the defender openness index only the role of the shooters he guards?

A shooter's residual (tight share minus his usual) can move with his role when the measurement drifts (the share of
twos with the defender within 2 ft fell from 19% to 11% and came back in 2024-25), and a center guards rim shooters
every year.  Here the residual is taken again within season and decile of the shooter's share of twos, and the
defender index's year-to-year repeat is read within defender position, with the same placebo.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, R, pairs  # noqa: E402

rng = np.random.default_rng(1)
s2 = pd.read_csv(OUT / "q4_shooter_seasons.csv")
s2["two_share"] = s2.band_fg2a / s2.band_fga
s2["dec"] = s2.groupby("season").two_share.transform(lambda v: pd.qcut(v, 10, labels=False, duplicates="drop"))
s2["resid_role"] = s2.resid - s2.groupby(["season", "dec"]).resid.transform(
    lambda v: np.average(v, weights=s2.loc[v.index, "band_fga"]))
pos = {}
for y in range(2018, 2027):
    o = pd.read_parquet(R / f"dashboards/tracking/defend_overall/{y}_RS.parquet").drop_duplicates("CLOSE_DEF_PERSON_ID")
    pos.update(dict(zip(o.CLOSE_DEF_PERSON_ID, o.PLAYER_POSITION)))
grp = {"G": "G", "G-F": "G", "F-G": "F", "F": "F", "F-C": "C", "C-F": "C", "C": "C"}
W = {}
for y in range(2018, 2027):
    ms = pd.read_parquet(R / f"dashboards/matchups/season/{y}_RS.parquet")
    W[y] = ms[["OFF_PLAYER_ID", "DEF_PLAYER_ID", "MATCHUP_TIME_SEC"]].rename(
        columns={"OFF_PLAYER_ID": "pid", "DEF_PLAYER_ID": "dfn", "MATCHUP_TIME_SEC": "w"})


def indices(col, shuffle=False):
    out = {}
    for y in range(2018, 2027):
        r = s2[s2.season == y][["pid", col]].rename(columns={col: "r"})
        if shuffle:
            r = r.assign(r=rng.permutation(r.r.to_numpy()))
        x = W[y].merge(r, on="pid")
        x["wr"] = x.w * x.r
        k = x.groupby("dfn").agg(wr=("wr", "sum"), w=("w", "sum"))
        k["idx"] = k.wr / k.w
        out[y] = k
    return out


def yoy(ix, group=None):
    rs = []
    for y in range(2018, 2026):
        j = ix[y].join(ix[y + 1], lsuffix="_a", rsuffix="_b", how="inner")
        j = j[(j.w_a > 20000) & (j.w_b > 20000)]
        if group:
            j = j[j.index.map(lambda p: grp.get(pos.get(p, ""), "?")) == group]
        rs.append(j.idx_a.corr(j.idx_b))
    return np.array(rs)


rows = []
for col in ["resid", "resid_role"]:
    real = indices(col)
    for group in [None, "G", "F", "C"]:
        r = yoy(real, group)
        pl = [yoy(indices(col, True), group).mean() for _ in range(40)]
        rows.append(dict(residual=col, defenders=group or "all", mean_r=r.mean(), min_r=r.min(), max_r=r.max(),
                         placebo_mean=np.mean(pl), placebo_sd=np.std(pl),
                         z=(r.mean() - np.mean(pl)) / np.std(pl)))
    if col == "resid_role":
        ix = real
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("DEFENDER OPENNESS INDEX, YEAR-TO-YEAR REPEAT (defender-seasons with 20,000+ matchup seconds both years)")
print(t.round(3).to_string(index=False))
t.to_csv(OUT / "q4_defender_index_yoy.csv", index=False)
# size: sd of the role-adjusted index among regular defenders, against the noise sd
k = pd.concat([ix[y].assign(season=y) for y in ix])
k = k[k.w > 20000]
print("sd of role-adjusted defender index (share of shots within 4 ft):", round(k.idx.std(), 4),
      "; sd of the shooters' role-adjusted residual:", round(s2.resid_role.std(), 4))
# per-season split by the drift: before 2024-25 vs after
real = indices("resid_role")
r = yoy(real)
print("year pairs:", list(zip(range(2018, 2026), np.round(r, 3))))

# game level with role control, using the shooter's 2025-26 two-point share decile
g = pd.read_csv(OUT / "q4_shooter_games.csv", dtype={"game_id": str})
g["two_share"] = g.band_fg2a / g.band_fga
g["dec"] = pd.qcut(g.two_share.rank(method="first"), 10, labels=False)
g["resid_role"] = g.resid - g.groupby("dec").resid.transform("mean")
m = pairs()
w = m[m.game_id.isin(set(g.game_id))][["game_id", "off", "dfn", "sec"]].rename(columns={"off": "pid", "sec": "w"})
dates = sorted(g.date.unique())
half = {d: i % 2 for i, d in enumerate(dates)}


def idx_from(rr, col):
    x = w.merge(rr[["game_id", "pid", col, "band_fga"]], on=["game_id", "pid"])
    x["ww"] = x.w * x.band_fga
    x["wr"] = x.ww * x[col]
    k = x.groupby("dfn").agg(wr=("wr", "sum"), ww=("ww", "sum"))
    k["idx"] = k.wr / k.ww
    return k


def split(rr, col):
    a = idx_from(rr[rr.date.map(half) == 0], col)
    b = idx_from(rr[rr.date.map(half) == 1], col)
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.ww_a > j.ww_a.quantile(0.3)) & (j.ww_b > j.ww_b.quantile(0.3))]
    return j.idx_a.corr(j.idx_b)


r0 = split(g, "resid_role")
pl = []
for _ in range(200):
    gg = g.copy()
    gg["resid_role"] = rng.permutation(gg.resid_role.to_numpy())
    pl.append(split(gg, "resid_role"))
print(f"GAME LEVEL, role-adjusted: odd vs even dates r {r0:.3f}; placebo {np.mean(pl):.3f} sd {np.std(pl):.3f}")
