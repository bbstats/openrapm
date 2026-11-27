"""Question 4: defender distance in the Second Spectrum era.

(a) The four closest-defender bands per shooter-game (13 dates of 2026-27) against the box score; the band mix on
    twos and threes, per game and per season 2018-2026.
(b) Does who guards a shooter move how open his shots are?  Tight share = attempts with the closest defender within
    4 ft (0-2 plus 2-4) over all band attempts.  A shooter's residual = his tight share minus his usual one.  A
    defender's index = the matchup-time-weighted mean residual of the shooters he guarded, leaving out the game (or
    the shooter) being predicted.  Split-half and year-to-year repeat of the defender index, with a placebo that
    shuffles the residuals across shooters.
(c) The hustle box score's contested shots per team-game against the opponent's tight-band attempts.
(d) How much of a shooter-game's tight share the play-by-play's own shot locations explain.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import DL, OUT, R, box, fg_attempts, hustle, pairs  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
BAD = {"0022600036", "0022600152", "0022600171"}
BANDS = {"0_2_Feet___Very_Tight": "b02", "2_4_Feet___Tight": "b24", "4_6_Feet___Open": "b46",
         "6__Feet___Wide_Open": "b6p"}
DATES = sorted({p.name.split("__")[0] for p in (DL / "shot_date").glob("*.parquet")})
rng = np.random.default_rng(0)


def band_frame(paths_by_band, keys):
    parts, teams = [], []
    for tag, path in paths_by_band.items():
        x = pd.read_parquet(path)[["PLAYER_ID", "PLAYER_LAST_TEAM_ID", "FGA", "FG2A", "FG3A", "FGM", "FG2M", "FG3M"]]
        x = x.rename(columns={"PLAYER_ID": "pid", "PLAYER_LAST_TEAM_ID": "team"})
        teams.append(x[["pid", "team"]])
        parts.append(x.groupby("pid")[["FGA", "FG2A", "FG3A", "FGM", "FG2M", "FG3M"]].sum().rename(
            columns=lambda c: f"{tag}_{c.lower()}"))
    out = pd.concat(parts, axis=1).fillna(0)
    out["team"] = pd.concat(teams).drop_duplicates("pid").set_index("pid").team.reindex(out.index)
    for k, v in keys.items():
        out[k] = v
    return out.reset_index()


def game_bands():
    gl = pd.read_parquet(R / "gamelog/2027_RS.parquet")
    gl["game_id"] = gl.GAME_ID.astype(str).str.zfill(10)
    gl["date"] = pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")
    parts = [band_frame({v: DL / f"shot_date/{d}__{k}.parquet" for k, v in BANDS.items()}, {"date": d}) for d in DATES]
    b = pd.concat(parts, ignore_index=True)
    b = b.merge(gl[["PLAYER_ID", "date", "game_id", "FGA", "FG3A"]].rename(columns={"PLAYER_ID": "pid"}),
                on=["pid", "date"], how="left")
    return b[~b.game_id.isin(BAD)]


def season_bands():
    parts = [band_frame({v: DL / f"shot_season/{s}__{k}.parquet" for k, v in BANDS.items()}, {"season": s})
             for s in range(2018, 2027)]
    return pd.concat(parts, ignore_index=True)


def add_shares(b):
    tags = list(BANDS.values())
    b["band_fga"] = b[[f"{t}_fga" for t in tags]].sum(axis=1)
    b["band_fg2a"] = b[[f"{t}_fg2a" for t in tags]].sum(axis=1)
    b["band_fg3a"] = b[[f"{t}_fg3a" for t in tags]].sum(axis=1)
    b["tight"] = b.b02_fga + b.b24_fga
    b["tight_share"] = b.tight / b.band_fga.where(b.band_fga > 0)
    b["tight2_share"] = (b.b02_fg2a + b.b24_fg2a) / b.band_fg2a.where(b.band_fg2a > 0)
    b["tight3_share"] = (b.b02_fg3a + b.b24_fg3a) / b.band_fg3a.where(b.band_fg3a > 0)
    return b


def mix(b, label):
    tags = list(BANDS.values())
    r = {}
    for kind in ["fg2a", "fg3a", "fga"]:
        tot = sum(b[f"{t}_{kind}"].sum() for t in tags)
        for t in tags:
            r[(kind, t)] = b[f"{t}_{kind}"].sum() / tot
    return pd.Series(r, name=label)


def defender_index(res, w, by_cols):
    """Matchup-weighted mean residual of the shooters each defender guarded."""
    x = w.merge(res, on=by_cols)
    x["wr"] = x.w * x.resid
    return x.groupby("dfn").agg(wr=("wr", "sum"), w=("w", "sum"))


def main():
    # ---------- (a) per shooter-game sums and mix
    b = add_shares(game_bands())
    print("shooter rows on the 13 dates", len(b), "unmatched to a game", b.game_id.isna().sum())
    ok = b.dropna(subset=["game_id"])
    d = ok.band_fga - ok.FGA
    print(f"\nBANDS vs BOX per shooter-game: n {len(ok)}, exact {(d == 0).mean():.3f}, bands short {(d < 0).mean():.3f},"
          f" over {(d > 0).mean():.3f}; totals bands {ok.band_fga.sum():.0f} box {ok.FGA.sum():.0f} "
          f"({ok.band_fga.sum() / ok.FGA.sum():.3f}); threes {ok.band_fg3a.sum() / ok.FG3A.sum():.3f}")
    print("gap distribution:", d.value_counts().sort_index().to_dict())
    s = add_shares(season_bands())
    mixes = [mix(ok, "2027 13 dates")] + [mix(s[s.season == y], str(y)) for y in range(2018, 2027)]
    mt = pd.concat(mixes, axis=1).T
    print("\nBAND MIX (share of attempts by closest-defender distance)")
    print(mt.round(3).to_string())
    mt.to_csv(OUT / "q4_band_mix.csv")
    # season sums vs league box
    for y in range(2018, 2027):
        gl = pd.read_parquet(R / f"gamelog/{y}_RS.parquet")
        ss = s[s.season == y]
        print(y, "season bands / box FGA", round(ss.band_fga.sum() / gl.FGA.sum(), 3), "threes",
              round(ss.band_fg3a.sum() / gl.FG3A.sum(), 3))

    # ---------- (b) game level: who guards moves openness?
    usual26 = s[(s.season == 2026) & (s.band_fga >= 150)].set_index("pid").tight_share
    g = ok[ok.band_fga >= 4].copy()
    # usual: his 2025-26 share if he had 150+ attempts, else his mean over his other dates on these 13
    tot = g.groupby("pid")[["tight", "band_fga"]].transform("sum")
    g["loo"] = (tot.tight - g.tight) / (tot.band_fga - g.band_fga).where(tot.band_fga - g.band_fga > 0)
    g["usual"] = g.pid.map(usual26).fillna(g.loo)
    g = g.dropna(subset=["usual", "tight_share"])
    g["resid"] = g.tight_share - g.usual
    print(f"\nGAME LEVEL: shooter-games {len(g)}, sd of tight share {g.tight_share.std():.3f}, sd of residual "
          f"{g.resid.std():.3f}; binomial noise alone at these counts {np.sqrt((g.usual * (1 - g.usual) / g.band_fga).mean()):.3f}")
    m = pairs()
    m = m[m.game_id.isin(set(g.game_id))]
    w = m[["game_id", "off", "dfn", "sec"]].rename(columns={"off": "pid", "sec": "w"})
    res = g[["game_id", "pid", "resid", "date", "band_fga"]]
    # weight each shooter-game residual by its attempts too (a 2-shot game says little)
    res_w = res.assign(resid=res.resid)
    dates = sorted(g.date.unique())
    half = {dt: i % 2 for i, dt in enumerate(dates)}

    def index_from(rr):
        x = w.merge(rr, on=["game_id", "pid"])
        x["ww"] = x.w * x.band_fga
        x["wr"] = x.ww * x.resid
        k = x.groupby("dfn").agg(wr=("wr", "sum"), ww=("ww", "sum"), shots=("band_fga", "sum"))
        k["idx"] = k.wr / k.ww
        return k

    def split_half(rr, label):
        a = index_from(rr[rr.date.map(half) == 0])
        bq = index_from(rr[rr.date.map(half) == 1])
        j = a.join(bq, lsuffix="_a", rsuffix="_b", how="inner")
        j = j[(j.ww_a > j.ww_a.quantile(0.3)) & (j.ww_b > j.ww_b.quantile(0.3))]
        return j.idx_a.corr(j.idx_b), len(j)

    r0, n0 = split_half(res_w, "real")
    plac = []
    for _ in range(200):
        sh = res_w.copy()
        sh["resid"] = rng.permutation(sh.resid.to_numpy())
        plac.append(split_half(sh, "placebo")[0])
    print(f"defender index, odd vs even dates: r {r0:.3f} (n {n0} defenders); placebo mean {np.mean(plac):.3f}, "
          f"sd {np.std(plac):.3f}")
    # predict a shooter-game residual from his defenders' index built on the other dates
    preds = []
    for dt in dates:
        k = index_from(res_w[res_w.date != dt])
        x = w[w.game_id.isin(set(g[g.date == dt].game_id))].merge(k[["idx"]], left_on="dfn", right_index=True,
                                                                    how="left").fillna({"idx": 0})
        x["wi"] = x.w * x.idx
        p = x.groupby(["game_id", "pid"]).agg(wi=("wi", "sum"), w=("w", "sum"))
        p["pred"] = p.wi / p.w
        preds.append(p.reset_index())
    pr = g.merge(pd.concat(preds), on=["game_id", "pid"])
    wts = pr.band_fga
    xm, ym = np.average(pr.pred, weights=wts), np.average(pr.resid, weights=wts)
    slope = np.sum(wts * (pr.pred - xm) * (pr.resid - ym)) / np.sum(wts * (pr.pred - xm) ** 2)
    rr = np.corrcoef(pr.pred, pr.resid)[0, 1]
    boot = []
    gids = pr.game_id.unique()
    for _ in range(300):
        pick = set(rng.choice(gids, len(gids)))
        q = pr[pr.game_id.isin(pick)]
        boot.append(np.corrcoef(q.pred, q.resid)[0, 1])
    print(f"shooter-game residual vs his defenders' index from other dates: r {rr:.3f} (se {np.std(boot):.3f}), "
          f"weighted slope {slope:.3f}, n {len(pr)}")

    # ---------- (b) season level 2018-2026
    s2 = s[s.band_fga >= 100].copy()
    # usual = mean tight share in his other seasons (attempt-weighted)
    tot = s2.groupby("pid")[["tight", "band_fga"]].transform("sum")
    s2["usual"] = (tot.tight - s2.tight) / (tot.band_fga - s2.band_fga).where(tot.band_fga - s2.band_fga > 0)
    s2 = s2.dropna(subset=["usual"])
    # remove the league's season-level shift
    lg = s2.groupby("season").apply(lambda q: np.average(q.tight_share - q.usual, weights=q.band_fga))
    s2["resid"] = s2.tight_share - s2.usual - s2.season.map(lg)
    print(f"\nSEASON LEVEL: shooter-seasons {len(s2)}, sd of residual {s2.resid.std():.3f}")
    rows = []
    idxs = {}
    for y in range(2018, 2027):
        ms = pd.read_parquet(R / f"dashboards/matchups/season/{y}_RS.parquet")
        ww = ms[["OFF_PLAYER_ID", "DEF_PLAYER_ID", "MATCHUP_TIME_SEC"]].rename(
            columns={"OFF_PLAYER_ID": "pid", "DEF_PLAYER_ID": "dfn", "MATCHUP_TIME_SEC": "w"})
        rr_ = s2[s2.season == y][["pid", "resid", "band_fga"]]
        x = ww.merge(rr_, on="pid")
        x["wr"] = x.w * x.resid
        k = x.groupby("dfn").agg(wr=("wr", "sum"), w=("w", "sum"))
        k["idx"] = k.wr / k.w
        idxs[y] = (k, x)
        # shooter's residual vs his defenders' index leaving him out
        x = x.merge(k[["wr", "w"]], left_on="dfn", right_index=True, suffixes=("", "_d"))
        x["loo"] = (x.wr_d - x.wr) / (x.w_d - x.w)
        x["wl"] = x.w * x.loo
        p = x.groupby("pid").agg(wl=("wl", "sum"), w=("w", "sum"), resid=("resid", "first"))
        p["pred"] = p.wl / p.w
        rows.append(dict(season=y, shooters=len(p), r_resid_vs_defenders=p.pred.corr(p.resid)))
    t = pd.DataFrame(rows)
    print(t.round(3).to_string(index=False))

    def yoy(idx_map):
        out = []
        for y in range(2018, 2026):
            a, bq = idx_map[y][0], idx_map[y + 1][0]
            j = a.join(bq, lsuffix="_a", rsuffix="_b", how="inner")
            j = j[(j.w_a > 20000) & (j.w_b > 20000)]
            out.append((j.idx_a.corr(j.idx_b), len(j)))
        return out

    real = yoy(idxs)
    print("defender index year to year:", [(round(r, 3), n) for r, n in real], "mean",
          round(np.mean([r for r, _ in real]), 3))
    # placebo: shuffle residuals across shooters within season
    pl = []
    for _ in range(50):
        fake = {}
        for y in range(2018, 2027):
            k, x = idxs[y]
            sh = s2[s2.season == y][["pid", "resid"]].copy()
            sh["resid"] = rng.permutation(sh.resid.to_numpy())
            xx = x.drop(columns=["resid"]).merge(sh, on="pid")
            xx["wr"] = xx.w * xx.resid
            kk = xx.groupby("dfn").agg(wr=("wr", "sum"), w=("w", "sum"))
            kk["idx"] = kk.wr / kk.w
            fake[y] = (kk, xx)
        pl.append(np.mean([r for r, _ in yoy(fake)]))
    print(f"placebo year to year: mean {np.mean(pl):.3f}, sd {np.std(pl):.3f}")
    # who are the extremes (2025 and 2026 averaged)
    k25, k26 = idxs[2025][0], idxs[2026][0]
    names = pd.read_parquet(R / "dashboards/tracking/defend_overall/2026_RS.parquet").drop_duplicates(
        "CLOSE_DEF_PERSON_ID").set_index("CLOSE_DEF_PERSON_ID")[["PLAYER_NAME", "PLAYER_POSITION"]]
    j = k25.join(k26, lsuffix="_25", rsuffix="_26", how="inner")
    j = j[(j.w_25 > 40000) & (j.w_26 > 40000)].join(names, how="left")
    j["both"] = (j.idx_25 + j.idx_26) / 2
    print("defenders whose shooters get the most TIGHT looks above their usual (2025 and 2026):")
    print(j.sort_values("both").tail(10)[["PLAYER_NAME", "PLAYER_POSITION", "idx_25", "idx_26"]].round(3).to_string())
    print("... and the most open:")
    print(j.sort_values("both").head(10)[["PLAYER_NAME", "PLAYER_POSITION", "idx_25", "idx_26"]].round(3).to_string())
    print("idx 2025 vs 2026 among these:", round(j.idx_25.corr(j.idx_26), 3), len(j))

    # ---------- (c) hustle contested vs opponent tight attempts, per team-game
    h = hustle()
    h = h[h.game_id.isin(set(ok.game_id))]
    ht = h.groupby(["game_id", "team"]).agg(c2=("contestedShots2pt", "sum"), c3=("contestedShots3pt", "sum"),
                                            c=("contestedShots", "sum")).reset_index()
    bt = ok.groupby(["game_id", "team"]).agg(fg2a=("band_fg2a", "sum"), fg3a=("band_fg3a", "sum"),
                                             t2=("b02_fg2a", "sum"), t2b=("b24_fg2a", "sum"),
                                             t3=("b02_fg3a", "sum"), t3b=("b24_fg3a", "sum")).reset_index()
    bt["tight2"] = bt.t2 + bt.t2b
    bt["tight3"] = bt.t3 + bt.t3b
    teams = ht[["game_id", "team"]]
    opp = ht.merge(teams.rename(columns={"team": "opp"}), on="game_id")
    opp = opp[opp.team != opp.opp]
    x = opp.merge(bt.rename(columns={"team": "opp"}), on=["game_id", "opp"])
    print(f"\nTEAM-GAMES {len(x)}: contested 2s per opponent 2PA {x.c2.sum() / x.fg2a.sum():.3f}, contested 3s per "
          f"opponent 3PA {x.c3.sum() / x.fg3a.sum():.3f}; tight 2s share {x.tight2.sum() / x.fg2a.sum():.3f}, "
          f"tight 3s share {x.tight3.sum() / x.fg3a.sum():.3f}")
    from numpy.linalg import lstsq
    for kind, cc, fa, tt in [("twos", "c2", "fg2a", "tight2"), ("threes", "c3", "fg3a", "tight3")]:
        r_raw = x[cc].corr(x[tt])
        # partial: residualize both on opponent attempts
        A = np.c_[np.ones(len(x)), x[fa]]
        ec = x[cc] - A @ lstsq(A, x[cc], rcond=None)[0]
        et = x[tt] - A @ lstsq(A, x[tt], rcond=None)[0]
        rp = np.corrcoef(ec, et)[0, 1]
        rs = (x[cc] / x[fa]).corr(x[tt] / x[fa])
        print(f"  {kind}: r(contested, opp tight) {r_raw:.3f}; partial r given opp attempts {rp:.3f}; r of shares "
              f"{rs:.3f}; se ~{1 / np.sqrt(len(x)):.3f}")

    # ---------- (d) the play-by-play's own shot locations explain how much of a shooter-game's tight share?
    sh = fg_attempts()
    sh = sh[sh.game_id.isin(set(g.game_id))]
    sh["z"] = np.where(sh.shot_value == 3, "three", np.where(sh.shot_dist <= 6, "r06",
                       np.where(sh.shot_dist <= 10, "r610", "mid")))
    zc = sh.pivot_table(index=["game_id", "shooter"], columns="z", values="made", aggfunc="size", fill_value=0)
    zc = zc.div(zc.sum(axis=1), axis=0).reset_index().rename(columns={"shooter": "pid"})
    q = g.merge(zc, on=["game_id", "pid"])
    from sklearn.linear_model import LinearRegression
    X = q[["r06", "r610", "mid"]].to_numpy()
    wq = q.band_fga.to_numpy()
    lr = LinearRegression().fit(X, q.tight_share, sample_weight=wq)
    r2 = lr.score(X, q.tight_share, sample_weight=wq)
    X2 = np.c_[X, q.usual]
    r2b = LinearRegression().fit(X2, q.tight_share, sample_weight=wq).score(X2, q.tight_share, sample_weight=wq)
    print(f"\nshooter-game tight share explained (weighted R^2, in sample): play-by-play zone mix {r2:.3f}; "
          f"plus his usual share {r2b:.3f}; n {len(q)}")
    g.to_csv(OUT / "q4_shooter_games.csv", index=False)
    s2.to_csv(OUT / "q4_shooter_seasons.csv", index=False)


if __name__ == "__main__":
    main()
