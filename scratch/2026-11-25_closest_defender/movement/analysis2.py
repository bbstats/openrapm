"""Held-out models, every one held out by game (5 folds, GroupKFold on game_id):
  dist   5c: how much of closest-defender distance the play-by-play predicts, and what each new source adds;
             split-half reliability of defenders' and shooters' average distance
  make   5d: the make model, play-by-play only, + true distance, + each proxy instead
  who    4b: the chance each of the five defenders was the closest, from what the NBA publishes per game
  effect 6 : defender make-percentage effects on truth and on the proxy chances

    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/analysis2.py dist make who effect
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
BL = ["0-2", "2-4", "4-6", "6+"]
SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
CTX = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
P_REG = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_child_samples=100,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=400, n_jobs=3, verbose=-1)
P_BIN = dict(P_REG, objective="binary")
P_MC = dict(P_REG, objective="multiclass", num_class=4)
FOLDS = 5


def show(name, df):
    print(f"\n== {name}\n{df.to_string()}")
    df.to_csv(TAB / f"{name}.csv")


def load():
    X = pd.read_parquet(TAB / "shots_clean.parquet")
    X = X[X.made >= 0].reset_index(drop=True)
    X["band"] = pd.cut(X.dist1, [0, 2, 4, 6, np.inf], labels=[0, 1, 2, 3], right=False).astype(int)
    # play-by-play inputs, coarse inside 10 ft (scorers log makes ~1 ft nearer the rim than misses)
    d = X.shot_dist.astype(float)
    X["pbp_dist"] = np.where(d < 6, 3.0, np.where(d < 10, 8.0, d))
    X["pbp_angle"] = np.degrees(np.arctan2(X.x.abs(), X.y.clip(lower=-50) + 1e-6)).where(d >= 10, 0.0)
    X["spot_c"] = pd.Categorical(X.spot, SPOTS).codes
    X["ctx_c"] = pd.Categorical(X.context, CTX).codes
    X["fold"] = -1
    g = X.game_id.to_numpy()
    for f, (_, te) in enumerate(GroupKFold(FOLDS).split(X, groups=g)):
        X.loc[te, "fold"] = f
    return X


PBP = ["spot_c", "pbp_dist", "pbp_angle", "value", "ctx_c", "secs_anchor", "period", "anchor_clock", "margin"]


def oof(X, cols, target, params, kind="reg"):
    out = np.zeros(len(X)) if kind != "mc" else np.zeros((len(X), 4))
    for f in range(FOLDS):
        tr, te = X.fold != f, X.fold == f
        m = (lgb.LGBMRegressor if kind == "reg" else lgb.LGBMClassifier)(**params)
        m.fit(X.loc[tr, cols], X.loc[tr, target])
        out[te.to_numpy()] = m.predict(X.loc[te, cols]) if kind == "reg" else (
            m.predict_proba(X.loc[te, cols])[:, 1] if kind == "bin" else m.predict_proba(X.loc[te, cols]))
    return out


def logo_mean(X, key, val, k=20.0):
    """Leave-this-game-out shrunk mean of `val` per `key` (ids < 0 get 0)."""
    s = X.groupby(key)[val].agg(["sum", "count"])
    gs = X.groupby([key, "game_id"])[val].agg(["sum", "count"])
    a = s.reindex(X[key]).to_numpy()
    b = gs.reindex(pd.MultiIndex.from_arrays([X[key], X.game_id])).to_numpy()
    num, den = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]
    out = num / (den + k)
    out[X[key].to_numpy() < 0] = 0.0
    return np.nan_to_num(out), np.nan_to_num(den)


def split_half(X, key, val, min_n=30):
    """Reliability of a per-`key` mean of `val` across odd and even games (by game id), with Spearman-Brown."""
    h = X.game_id.str[-4:].astype(int) % 2
    a = X[h == 0].groupby(key)[val].agg(["mean", "count"])
    b = X[h == 1].groupby(key)[val].agg(["mean", "count"])
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.count_a >= min_n) & (j.count_b >= min_n)]
    if len(j) < 10:
        return dict(players=len(j), r=np.nan, r_full=np.nan, shots_per_half=np.nan, sd_of_means=np.nan)
    r = np.corrcoef(j.mean_a, j.mean_b)[0, 1]
    return dict(players=len(j), r=round(r, 3), r_full=round(2 * r / (1 + r), 3),
                shots_per_half=int(np.median((j.count_a + j.count_b) / 2)),
                sd_of_means=round(np.sqrt(max(np.cov(j.mean_a, j.mean_b)[0, 1], 0)), 3))


def band_counts(X, leave_out):
    """The shooter's attempts that game in each band, same shot value (as the NBA serves per game)."""
    key = ["game_id", "shooter", "value"]
    c = pd.get_dummies(X.band).astype(float).reindex(columns=[0, 1, 2, 3], fill_value=0)
    c.columns = [f"gb{k}" for k in range(4)]
    tot = pd.concat([X[key], c], axis=1).groupby(key).transform("sum")
    if leave_out:
        tot = tot - c
    n = tot.sum(axis=1)
    sh = tot.div(n.where(n > 0, np.nan), axis=0)
    sh.columns = [f"{c}_share" for c in tot.columns]
    return pd.concat([tot, sh, n.rename("gb_n")], axis=1)


def r2(y, p):
    return 1 - np.mean((y - p) ** 2) / np.var(y)


def mc_loss(Y, P):
    return -np.mean(np.log(np.clip(P[np.arange(len(Y)), Y], 1e-12, 1)))


def clustered_se(diff, games):
    g = pd.Series(diff).groupby(games).sum()
    return np.sqrt(len(g) * g.var()) / len(diff)


# ------------------------------------------------------------------ 5c
def dist_section(X):
    y = X.dist1.to_numpy()
    base_shares = np.bincount(X.band, minlength=4) / len(X)
    rows = [dict(inputs="league average only", r2=0.0, mae_ft=np.mean(np.abs(y - np.median(y))),
                 band_logloss=mc_loss(X.band.to_numpy(), np.tile(base_shares, (len(X), 1))),
                 band_acc=float(np.mean(X.band == np.argmax(base_shares))))]
    p_pbp = oof(X, PBP, "dist1", P_REG)
    X["resid_pbp"] = y - p_pbp
    X["dist_pbp_pred"] = p_pbp
    pm = oof(X, PBP, "band", P_MC, "mc")
    rows.append(dict(inputs="play-by-play", r2=r2(y, p_pbp), mae_ft=np.mean(np.abs(y - p_pbp)),
                     band_logloss=mc_loss(X.band.to_numpy(), pm), band_acc=float(np.mean(pm.argmax(1) == X.band))))
    # habits, leave-this-game-out, from the play-by-play model's held-out residual
    X["hab_closest"], _ = logo_mean(X, "d1", "resid_pbp")
    X["hab_guard"], _ = logo_mean(X.assign(g=X.guard.astype(np.int64)), "g", "resid_pbp")
    X["hab_shooter"], _ = logo_mean(X, "shooter", "resid_pbp")
    bc_in = band_counts(X, leave_out=False)
    bc_out = band_counts(X, leave_out=True)
    for c in bc_in.columns:
        X[f"in_{c}"], X[f"out_{c}"] = bc_in[c].to_numpy(), bc_out[c].to_numpy()
    arms = {
        "+ guarding defender's habit (who guards the shooter, other games)": ["hab_guard"],
        "+ true closest defender's habit (other games)": ["hab_closest"],
        "+ shooter's habit (other games)": ["hab_shooter"],
        "+ shooter's band counts this game, this shot left out": [f"out_{c}" for c in bc_in.columns],
        "+ shooter's band counts this game, as published (this shot in)": [f"in_{c}" for c in bc_in.columns],
        "+ guard habit + shooter habit + published band counts": ["hab_guard", "hab_shooter"] + [f"in_{c}" for c in bc_in.columns],
    }
    for nm, extra in arms.items():
        p = oof(X, PBP + extra, "dist1", P_REG)
        pm = oof(X, PBP + extra, "band", P_MC, "mc")
        rows.append(dict(inputs=nm, r2=r2(y, p), mae_ft=np.mean(np.abs(y - p)),
                         band_logloss=mc_loss(X.band.to_numpy(), pm), band_acc=float(np.mean(pm.argmax(1) == X.band))))
        X[f"pred_{len(rows)}"] = p
    show("distance_predictability", pd.DataFrame(rows).set_index("inputs").round(4))
    # placebo: band counts from a random other shooter-game of the same value
    rng = np.random.default_rng(0)
    perm = X.groupby("value").sample(frac=1.0, random_state=1).index
    Xp = X.copy()
    cols = [f"in_{c}" for c in bc_in.columns]
    for v in (2, 3):
        ix = X.index[X.value == v]
        Xp.loc[ix, cols] = X.loc[rng.permutation(ix), cols].to_numpy()
    p = oof(Xp, PBP + cols, "dist1", P_REG)
    print("placebo, published band counts shuffled across shots: r2", round(r2(y, p), 4))
    # split-half reliability of average distance (raw, and the play-by-play residual)
    rel = []
    for who, key in (("closest defender", "d1"), ("guarding defender", "guard"), ("shooter", "shooter")):
        for v in (2, 3):
            s = X[X.value == v]
            for val in ("dist1", "resid_pbp"):
                rel.append(dict(player=who, shots=f"{v}s", measure=val, **split_half(s, key, val)))
    show("distance_reliability", pd.DataFrame(rel).set_index(["player", "shots", "measure"]))
    X[["game_id", "action_number", "resid_pbp", "dist_pbp_pred", "hab_closest", "hab_guard", "hab_shooter"]
      + [c for c in X.columns if c.startswith("in_") or c.startswith("out_")]].to_parquet(TAB / "dist_features.parquet")
    return X


# ------------------------------------------------------------------ 5d
def make_section(X):
    F = pd.read_parquet(TAB / "dist_features.parquet")
    X = X.drop(columns=[c for c in F.columns if c in X.columns and c not in ("game_id", "action_number")])
    X = X.merge(F, on=["game_id", "action_number"], how="left")
    y = X.made.to_numpy()
    X["close05"] = X.dist1_05 - X.dist1
    arms = {
        "play-by-play": PBP,
        "+ true closest-defender distance": PBP + ["dist1"],
        "+ true distance, second closest, closing over 0.5 s": PBP + ["dist1", "dist2", "close05"],
        "+ distance predicted from the play-by-play": PBP + ["dist_pbp_pred"],
        "+ guarding defender's habit": PBP + ["hab_guard"],
        "+ true closest defender's habit": PBP + ["hab_closest"],
        "+ shooter's habit": PBP + ["hab_shooter"],
        "+ shooter's band counts, this shot left out": PBP + [c for c in X.columns if c.startswith("out_gb")],
        "+ shooter's band counts as published (this shot in)": PBP + [c for c in X.columns if c.startswith("in_gb")],
        "+ guard habit + shooter habit + published band counts": PBP + ["hab_guard", "hab_shooter"] + [c for c in X.columns if c.startswith("in_gb")],
    }
    rng = np.random.default_rng(0)
    Xp = X.copy()
    for sp in SPOTS:
        ix = X.index[X.spot == sp]
        Xp.loc[ix, "dist1"] = X.loc[rng.permutation(ix), "dist1"].to_numpy()
    res, L = [], {}
    for nm, cols in arms.items():
        p = np.clip(oof(X, cols, "made", P_BIN, "bin"), 1e-6, 1 - 1e-6)
        L[nm] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    p = np.clip(oof(Xp, PBP + ["dist1"], "made", P_BIN, "bin"), 1e-6, 1 - 1e-6)
    L["placebo: true distance shuffled within spot"] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    base = L["play-by-play"]
    gain_true = base.mean() - L["+ true closest-defender distance"].mean()
    for nm, l in L.items():
        d = l - base
        res.append(dict(inputs=nm, logloss=l.mean(), per1000_vs_pbp=1000 * d.mean(),
                        se_per1000=1000 * clustered_se(d, X.game_id.to_numpy()),
                        share_of_true_gain=(base.mean() - l.mean()) / gain_true))
    show("make_model", pd.DataFrame(res).set_index("inputs").round(4))
    by = []
    for v in (2, 3):
        m = (X.value == v).to_numpy()
        b = base[m].mean()
        g = b - L["+ true closest-defender distance"][m].mean()
        r = dict(shots=f"{v}s", n=int(m.sum()), pbp=b, true_gain_per1000=1000 * g)
        for nm in ["+ guarding defender's habit", "+ shooter's habit", "+ shooter's band counts as published (this shot in)",
                   "+ guard habit + shooter habit + published band counts"]:
            r[nm + " share"] = (b - L[nm][m].mean()) / g
        by.append(r)
    show("make_model_by_value", pd.DataFrame(by).set_index("shots").round(4))


def make2_section(X):
    """The same, with the shooter's make skill from other games in every arm (so a habit cannot stand in for it)."""
    F = pd.read_parquet(TAB / "dist_features.parquet")
    X = X.drop(columns=[c for c in F.columns if c in X.columns and c not in ("game_id", "action_number")])
    X = X.merge(F, on=["game_id", "action_number"], how="left")
    y = X.made.to_numpy()
    p0 = np.clip(oof(X, PBP, "made", P_BIN, "bin"), 1e-6, 1 - 1e-6)
    X["mres0"] = y - p0
    for v in (2, 3):
        key = np.where(X.value == v, X.shooter, -1)
        X[f"skill{v}"], _ = logo_mean(X.assign(sk=key, r=np.where(X.value == v, X.mres0, np.nan)), "sk", "r", k=50)
    base = PBP + ["skill2", "skill3"]
    arms = {
        "play-by-play + shooter skill": base,
        "+ true closest-defender distance": base + ["dist1"],
        "+ guarding defender's habit": base + ["hab_guard"],
        "+ shooter's habit": base + ["hab_shooter"],
        "+ shooter's band counts as published (this shot in)": base + [c for c in X.columns if c.startswith("in_gb")],
        "+ guard habit + shooter habit + published band counts": base + ["hab_guard", "hab_shooter"] + [c for c in X.columns if c.startswith("in_gb")],
        "placebo: + only his number of attempts of this value this game": base + ["in_gb_n"],
        "+ band shares only, this shot in (no attempt total)": base + [f"in_gb{k}_share" for k in range(4)],
        "+ band shares only, this shot left out": base + [f"out_gb{k}_share" for k in range(4)],
        "+ true distance + band shares, this shot in": base + ["dist1"] + [f"in_gb{k}_share" for k in range(4)],
        "+ true distance + shooter's habit": base + ["dist1", "hab_shooter"],
        "+ true distance + band shares, this shot left out": base + ["dist1"] + [f"out_gb{k}_share" for k in range(4)],
        "+ true distance + his number of attempts of this value": base + ["dist1", "in_gb_n"],
    }
    L = {}
    for nm, cols in arms.items():
        p = np.clip(oof(X, cols, "made", P_BIN, "bin"), 1e-6, 1 - 1e-6)
        L[nm] = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    b = L["play-by-play + shooter skill"]
    g = b.mean() - L["+ true closest-defender distance"].mean()
    res = []
    for nm, l in L.items():
        d = l - b
        res.append(dict(inputs=nm, logloss=l.mean(), per1000_vs_base=1000 * d.mean(),
                        se_per1000=1000 * clustered_se(d, X.game_id.to_numpy()), share_of_true_gain=(b.mean() - l.mean()) / g))
    show("make_model_with_shooter_skill", pd.DataFrame(res).set_index("inputs").round(4))
    by = []
    for v in (2, 3):
        m = (X.value == v).to_numpy()
        for nm, l in L.items():
            d = (l - b)[m]
            by.append(dict(shots=f"{v}s", inputs=nm, per1000_vs_base=1000 * d.mean(),
                           se_per1000=1000 * clustered_se(d, X.game_id.to_numpy()[m])))
    show("make_model_with_shooter_skill_by_value", pd.DataFrame(by).set_index(["shots", "inputs"]).round(3))


# ------------------------------------------------------------------ 4b
def who_section(X):
    P = pd.read_parquet(TAB / "pairs.parquet")
    P = P[P.rule == "B"]
    R = pd.read_parquet(TAB / "roster.parquet").drop_duplicates(["game_id", "player_id"])
    from openrapm.data.bio import player_bio
    from openrapm.data.config import load_config
    ht = player_bio(load_config()).set_index("player_id")["height"]
    posmap = R.drop_duplicates("player_id").set_index("player_id")["position"]
    att_tot = P.groupby(["game_id", "attacker"]).secs.sum().rename("att_secs")
    P = P.join(att_tot, on=["game_id", "attacker"])
    P["tshare"] = P.secs / P.att_secs
    # pair attempts this game: the shooter's attempts on which this defender was assigned at the release
    pa = X.groupby(["game_id", "shooter", "guardB_rel"]).size().rename("pair_fga")
    rows = []
    for k in range(1, 6):
        d = X[["game_id", "action_number", "shooter", "value", "spot_c", "ctx_c", "pbp_dist", "fold", "made",
               "sh_height", "guardB_rel", "blocker", "and_one", "fouler"]].copy()
        d["def"] = X[f"d{k}"].to_numpy()
        d["y"] = (k == 1)
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D = D.merge(P[["game_id", "attacker", "defender", "tshare", "secs"]], left_on=["game_id", "shooter", "def"],
                right_on=["game_id", "attacker", "defender"], how="left").drop(columns=["attacker", "defender"])
    D[["tshare", "secs"]] = D[["tshare", "secs"]].fillna(0)
    D = D.join(pa, on=["game_id", "shooter", "def"])
    D["pair_fga"] = D.pair_fga.fillna(0)
    D["sh_fga"] = D.groupby(["game_id", "shooter"]).action_number.transform("nunique")
    D["pair_fga_out"] = D.pair_fga - (D["def"] == D.guardB_rel)
    D["pair_fga_share"] = D.pair_fga / D.sh_fga
    D["pair_fga_out_share"] = D.pair_fga_out / (D.sh_fga - 1).clip(lower=1)
    D["d_height"] = D["def"].map(ht)
    D["hdiff"] = D.d_height - D.sh_height
    D["abs_hdiff"] = D.hdiff.abs()
    D["d_pos"] = D["def"].map(posmap).fillna("").str[0].map({"G": 0, "F": 1, "C": 2}).fillna(1)
    D["sh_pos"] = D.shooter.map(posmap).fillna("").str[0].map({"G": 0, "F": 1, "C": 2}).fillna(1)
    # the defender's closest-defender rate from other games (the NBA's per-defender season counts stand in)
    on = D.groupby(["def", "game_id"]).y.agg(["sum", "count"])
    tot = on.groupby("def").sum()
    a = tot.reindex(D["def"]).to_numpy()
    b = on.reindex(pd.MultiIndex.from_arrays([D["def"], D.game_id])).to_numpy()
    D["def_rate"] = (a[:, 0] - b[:, 0] + 0.2 * 20) / (a[:, 1] - b[:, 1] + 20)
    D["inside"] = (D.spot_c <= 1).astype(int)
    on2 = D.groupby(["def", "inside", "game_id"]).y.agg(["sum", "count"])
    tot2 = on2.groupby(["def", "inside"]).sum()
    a = tot2.reindex(pd.MultiIndex.from_arrays([D["def"], D.inside])).to_numpy()
    b = on2.reindex(pd.MultiIndex.from_arrays([D["def"], D.inside, D.game_id])).to_numpy()
    D["def_rate_spot"] = (a[:, 0] - b[:, 0] + 0.2 * 20) / (a[:, 1] - b[:, 1] + 20)
    for c in ("tshare", "pair_fga_share", "pair_fga_out_share", "abs_hdiff", "def_rate"):
        asc = c == "abs_hdiff"
        D[f"rk_{c}"] = D.groupby(["game_id", "action_number"])[c].rank(ascending=asc, method="average")
    D = D.sort_values(["game_id", "action_number", "y"], ascending=[True, True, False]).reset_index(drop=True)
    shot_key = D.game_id + "_" + D.action_number.astype(str)
    D["shot"] = pd.factorize(shot_key)[0]
    base = ["spot_c", "ctx_c", "pbp_dist", "value", "sh_height", "sh_pos"]
    arms = {
        "height only": base + ["d_height", "hdiff", "abs_hdiff", "rk_abs_hdiff", "d_pos"],
        "matchup time shares only": base + ["tshare", "rk_tshare"],
        "time shares + heights + positions": base + ["tshare", "rk_tshare", "d_height", "hdiff", "abs_hdiff", "rk_abs_hdiff", "d_pos"],
        "+ pair attempts, this shot left out": base + ["tshare", "rk_tshare", "d_height", "hdiff", "abs_hdiff", "rk_abs_hdiff", "d_pos", "pair_fga_out_share", "rk_pair_fga_out_share", "pair_fga_out"],
        "+ pair attempts as published (this shot in)": base + ["tshare", "rk_tshare", "d_height", "hdiff", "abs_hdiff", "rk_abs_hdiff", "d_pos", "pair_fga_share", "rk_pair_fga_share", "pair_fga", "sh_fga"],
        "+ as published + defender's closest rate from other games": base + ["tshare", "rk_tshare", "d_height", "hdiff", "abs_hdiff", "rk_abs_hdiff", "d_pos", "pair_fga_share", "rk_pair_fga_share", "pair_fga", "sh_fga", "def_rate", "def_rate_spot", "rk_def_rate"],
    }

    def score(prob, nm, extra=None):
        ps = pd.Series(prob)
        p = (ps / ps.groupby(D.shot).transform("sum")).to_numpy()
        true = D.y.to_numpy()
        pt = p[true]
        top = pd.Series(p).groupby(D.shot).idxmax().to_numpy()
        acc = true[top].mean()
        out = dict(inputs=nm, top1=acc, chance_to_true=pt.mean(), logloss=-np.mean(np.log(np.clip(pt, 1e-9, 1))))
        out.update(extra or {})
        return out, p

    res = []
    rng = np.random.default_rng(0)
    u = rng.random(len(D)) * 1e-6
    res.append(dict(inputs="blind chance", top1=0.2, chance_to_true=0.2, logloss=np.log(5)))
    for nm, rule in (("rule: closest in height", -D.abs_hdiff + u), ("rule: most matchup time on the shooter", D.tshare + u)):
        top = rule.groupby(D.shot).idxmax().to_numpy()
        res.append(dict(inputs=nm, top1=D.y.to_numpy()[top].mean(), chance_to_true=np.nan, logloss=np.nan))
    keep_p = {}
    for nm, cols in arms.items():
        prob = np.zeros(len(D))
        for f in range(FOLDS):
            tr, te = (D.fold != f).to_numpy(), (D.fold == f).to_numpy()
            m = lgb.LGBMClassifier(**P_BIN)
            m.fit(D.loc[tr, cols], D.loc[tr, "y"])
            prob[te] = m.predict_proba(D.loc[te, cols])[:, 1]
        r, p = score(prob, nm)
        res.append(r)
        keep_p[nm] = p
    show("who_closest_model", pd.DataFrame(res).set_index("inputs").round(4))
    # by spot, the best arm without and with the shot itself
    best = "+ pair attempts as published (this shot in)"
    nobest = "time shares + heights + positions"
    sp = []
    shot_spot = D.groupby("shot").spot_c.first()
    for k, s in enumerate(SPOTS):
        m = D.spot_c.to_numpy() == k
        t = D.y.to_numpy() & m
        r = dict(spot=s, shots=int(t.sum()))
        for nm in (nobest, best):
            r[nm + ": chance to true"] = keep_p[nm][t].mean()
            top = pd.Series(keep_p[nm]).groupby(D.shot).idxmax()
            top = top[shot_spot == k].to_numpy()
            r[nm + ": top1"] = D.y.to_numpy()[top].mean()
        sp.append(r)
    show("who_closest_by_spot", pd.DataFrame(sp).set_index("spot").round(3))
    D["p_best"] = keep_p[best]
    D["p_nopair"] = keep_p[nobest]
    D[["game_id", "action_number", "def", "y", "p_best", "p_nopair", "fold"]].to_parquet(TAB / "who_chances.parquet")


# ------------------------------------------------------------------ 6
def effect_section(X):
    C = pd.read_parquet(TAB / "who_chances.parquet")
    y = X.made.to_numpy()
    p = np.clip(oof(X, PBP + ["dist1"], "made", P_BIN, "bin"), 1e-6, 1 - 1e-6)
    X["mres"] = y - p
    p0 = np.clip(oof(X, PBP, "made", P_BIN, "bin"), 1e-6, 1 - 1e-6)
    X["mres0"] = y - p0
    C = C.merge(X[["game_id", "action_number", "mres", "mres0", "value", "blocker", "made"]], on=["game_id", "action_number"])
    h = C.game_id.str[-4:].astype(int) % 2
    C["half"] = h
    out = []
    eff = {}
    for v in (2, 3):
        for nm, w in (("true closest defender", C.y.astype(float)), ("proxy chances, no pair attempts", C.p_nopair),
                      ("proxy chances, pair attempts as published", C.p_best),
                      ("proxy, the blocker set to certain on blocked shots", np.where(C.blocker.notna(), (C["def"] == C.blocker).astype(float), C.p_best))):
            s = C[(C.value == v)].assign(w=np.asarray(w)[(C.value == v).to_numpy()])
            s = s.assign(wr=s.w * s.mres)
            g = s.groupby(["def", "half"])[["wr", "w"]].sum().unstack("half")
            g = g[(g[("w", 0)] >= 40) & (g[("w", 1)] >= 40)]
            a, b = g[("wr", 0)] / g[("w", 0)], g[("wr", 1)] / g[("w", 1)]
            r = np.corrcoef(a, b)[0, 1]
            full = s.groupby("def")[["wr", "w"]].sum()
            full = full[full.w >= 80]
            eff[(v, nm)] = full.wr / full.w
            out.append(dict(shots=f"{v}s", credit=nm, defenders=len(g), split_half_r=round(r, 3),
                            r_full=round(2 * r / (1 + r), 3), sd_pts=round(100 * np.sqrt(max(np.cov(a, b)[0, 1], 0)), 2)))
    T = pd.DataFrame(out)
    cr = []
    for v in (2, 3):
        t = eff[(v, "true closest defender")]
        for nm in ("proxy chances, no pair attempts", "proxy chances, pair attempts as published",
                   "proxy, the blocker set to certain on blocked shots"):
            q = eff[(v, nm)].reindex(t.index).dropna()
            cr.append(dict(shots=f"{v}s", credit=nm, corr_with_truth=round(np.corrcoef(t.reindex(q.index), q)[0, 1], 3)))
    show("defender_effect_reliability", T.set_index(["shots", "credit"]))
    show("defender_effect_vs_truth", pd.DataFrame(cr).set_index(["shots", "credit"]))
    # the block trap on truth: blocks per closest-defender attempt against the shift the override causes
    b = X[X.blocker.notna()].groupby("blocker").size()
    s2 = C[C.value == 2]
    n2 = s2[s2.y].groupby("def").size()
    rate = (b / n2).dropna()
    d = (eff[(2, "proxy, the blocker set to certain on blocked shots")] - eff[(2, "proxy chances, pair attempts as published")]).dropna()
    j = pd.concat([rate.rename("blocks_per_closest_2"), (100 * d).rename("override_shift_pts")], axis=1).dropna()
    top = j.sort_values("blocks_per_closest_2", ascending=False)
    print("\nblock trap, twos: corr(block rate, shift from the override)", round(j.corr().iloc[0, 1], 3),
          "; mean shift for the top 20 shot-blockers", round(top.head(20).override_shift_pts.mean(), 2),
          "pts; for the rest", round(top.iloc[20:].override_shift_pts.mean(), 2), "pts")
    tt = (100 * (eff[(2, "proxy, the blocker set to certain on blocked shots")] - eff[(2, "true closest defender")])).dropna()
    j2 = pd.concat([rate.rename("rate"), tt.rename("err")], axis=1).dropna().sort_values("rate", ascending=False)
    print("error against truth, override arm, top 20 shot-blockers", round(j2.head(20).err.mean(), 2),
          "pts; rest", round(j2.iloc[20:].err.mean(), 2))
    tt = (100 * (eff[(2, "proxy chances, pair attempts as published")] - eff[(2, "true closest defender")])).dropna()
    j3 = pd.concat([rate.rename("rate"), tt.rename("err")], axis=1).dropna().sort_values("rate", ascending=False)
    print("error against truth, proxy arm without override, top 20 shot-blockers", round(j3.head(20).err.mean(), 2),
          "pts; rest", round(j3.iloc[20:].err.mean(), 2))


def main():
    X = load()
    print("attempts", len(X), "games", X.game_id.nunique())
    secs = sys.argv[1:] or ["dist", "make", "who", "effect"]
    if "dist" in secs:
        dist_section(X)
    if "make" in secs:
        make_section(X)
    if "make2" in secs:
        make2_section(X)
    if "who" in secs:
        who_section(X)
    if "effect" in secs:
        effect_section(X)


if __name__ == "__main__":
    main()
