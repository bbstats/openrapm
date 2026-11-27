"""Questions 2 and 3: the chance that each of the five defenders on the floor was the closest one.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q2_proxy.py
reads  out/long.parquet;  writes out/proxy_chances.parquet (held-out chances per shot and defender), out/q2.txt

A tree model of a softmax over the five defenders (LightGBM with a custom objective: gradient p - y, hessian
p(1 - p), rows grouped five to a shot), held out by game in 5 folds.  Feature sets:
  box_bio        heights, weights, positions, shot location, how the possession reached the shot, each defender's
                 season box-score rates with the game left out (blocks, fouls, defensive rebounds, steals, minutes)
  box_bio_pair   + the defender-shooter pair's blocks, shooting fouls and steals in the season's other games, and the
                 shooter's attempts with that defender on the floor (play-by-play, every season since 1997)
  +after         + known after the result: is the blocker, is the shooting fouler, made, assisted, and-one
  +tracking      + the NBA's season tracking totals (question 3); these include the scored game
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from common import OUT, SPOTS, group_folds

L = pd.read_parquet(OUT / "long.parquet")
n = len(L) // 5
assert (L.shot.to_numpy().reshape(n, 5) == np.arange(n)[:, None]).all()
y = L.y_true.to_numpy()
folds5 = group_folds(L.game_id)
fold = folds5[::5]
spot = L.spot.to_numpy()[::5]

SHOT = ["x", "y", "shot_dist", "spot_i", "ctx_i", "value", "period", "s_h", "s_w", "s_pos", "s_hrank"]
DEF = ["d_h", "d_w", "d_pos", "dh_diff", "dh_abs", "dw_diff", "same_pos", "pos_gap", "d_hrank", "d_h_vs5", "rank_gap",
       "rank_abs", "is_nearest_h"]
BOX = ["d_season_min", "d_blk36", "d_pf36", "d_dreb36", "d_stl36", "d_blk36_share5", "d_pf36_share5",
       "d_dreb36_share5", "d_stl36_share5", "d_season_min_share5"]
PAIR = ["pair_n", "pair_blk", "pair_sfoul", "pair_stl", "pair_blk_rate", "pair_sfoul_rate", "pair_stl_rate",
        "pair_blk_share5", "pair_sfoul_share5", "pair_stl_share5"]
AFTER = ["is_blocker", "is_fouler", "has_block", "has_foul", "made", "assisted", "and_one"]
TRK = ["trk_all36", "trk_all_share5", "trk_236", "trk_2_share5", "trk_336", "trk_3_share5", "trk_lt636",
       "trk_lt6_share5", "trk_rim36", "trk_rim_share5"]
SETS = {
    "height_pos_only": SHOT + DEF,
    "box_bio": SHOT + DEF + BOX,
    "box_bio_pair": SHOT + DEF + BOX + PAIR,
    "box_bio_pair+after": SHOT + DEF + BOX + PAIR + AFTER,
    "box_bio_pair+tracking": SHOT + DEF + BOX + PAIR + TRK,
    "box_bio_pair+tracking+after": SHOT + DEF + BOX + PAIR + TRK + AFTER,
}


def softmax5(raw):
    r = raw.reshape(-1, 5)
    r = r - r.max(1, keepdims=True)
    e = np.exp(r)
    return (e / e.sum(1, keepdims=True)).ravel()


def obj(preds, data):
    p = softmax5(preds)
    yy = data.get_label()
    return p - yy, np.maximum(p * (1 - p), 1e-6)


PARAMS = dict(objective=obj, learning_rate=0.1, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=3, verbose=-1, seed=0)


def fit_predict(cols, rounds=1500):
    X = L[cols].to_numpy(np.float32)
    out = np.zeros(len(L))
    for k in range(5):
        tr = folds5 != k
        te = ~tr
        # inner split by game for the number of rounds
        trg = np.unique(L.game_id[tr])
        rng = np.random.default_rng(k)
        val_games = set(rng.choice(trg, size=len(trg) // 8, replace=False))
        isval = L.game_id.isin(val_games).to_numpy() & tr
        fit = tr & ~isval
        dfit = lgb.Dataset(X[fit], y[fit], init_score=np.zeros(fit.sum()), free_raw_data=False)
        dval = lgb.Dataset(X[isval], y[isval], init_score=np.zeros(isval.sum()), reference=dfit)

        def ll(preds, data):
            p = softmax5(preds).reshape(-1, 5)
            t = data.get_label().reshape(-1, 5)
            return "ll5", float(-np.mean(np.log((p * t).sum(1) + 1e-12))), False
        bst = lgb.train(PARAMS, dfit, rounds, valid_sets=[dval], feval=ll,
                        callbacks=[lgb.early_stopping(40, verbose=False)])
        out[te] = softmax5(bst.predict(X[te], num_iteration=bst.best_iteration, raw_score=True))
        if k == 0:
            imp = pd.Series(bst.feature_importance("gain"), index=cols).sort_values(ascending=False)
            print(f"  fold 0 rounds {bst.best_iteration}; top gains: "
                  + ", ".join(f"{c} {v / imp.sum():.2f}" for c, v in imp.head(10).items()), flush=True)
    return out


def score(p, label, mask=None):
    P = p.reshape(-1, 5)
    T = y.reshape(-1, 5)
    rows = []
    for s in ["all"] + SPOTS:
        m = np.ones(n, bool) if s == "all" else (spot == s)
        if mask is not None:
            m = m & mask
        if m.sum() == 0:
            continue
        pt = (P[m] * T[m]).sum(1)
        top = P[m].argmax(1) == T[m].argmax(1)
        rows.append(dict(set=label, spot=s, shots=int(m.sum()), top1=top.mean(), top1_se=np.sqrt(top.mean() * (1 - top.mean()) / m.sum()),
                         mean_p_true=pt.mean(), log_loss=-np.mean(np.log(np.clip(pt, 1e-9, 1)))))
    return rows


def rule_chances(flag, eps_grid=np.linspace(0.01, 0.99, 99)):
    """A 0/1 rule (ties split) mixed with blind chance; the mix weight is the best on the whole sample (generous to
    the rule)."""
    F = flag.reshape(-1, 5).astype(float)
    none = F.sum(1) == 0
    F[none] = 1
    F = F / F.sum(1, keepdims=True)
    T = y.reshape(-1, 5)
    best = min(eps_grid, key=lambda e: -np.mean(np.log((((1 - e) * F + e / 5) * T).sum(1))))
    return ((1 - best) * F + best / 5).ravel(), best


def main():
    rows = []
    rows += score(np.full(len(L), 0.2), "blind chance 20%")
    for name, col in [("nearest in height to the shooter", "is_nearest_h"), ("same position", "same_pos")]:
        p, e = rule_chances(L[col].to_numpy())
        print(f"{name}: mixed with blind chance at weight {e:.2f}")
        rows += score(p, name)
    rank = (L.rank_abs.to_numpy().reshape(-1, 5) == L.rank_abs.to_numpy().reshape(-1, 5).min(1, keepdims=True)).ravel()
    p, e = rule_chances(rank)
    rows += score(p, "height-rank counterpart")
    saved = pd.DataFrame({"shot": L.shot, "cand": L.cand, "y_true": y})
    for name, cols in SETS.items():
        print(f"fitting {name} ({len(cols)} inputs)", flush=True)
        p = fit_predict(cols)
        saved["p_" + name] = p
        rows += score(p, name)
        saved.to_parquet(OUT / "proxy_chances.parquet", index=False)
        tab = pd.DataFrame(rows)
        tab.to_csv(OUT / "q2_scores.csv", index=False)
    tab = pd.DataFrame(rows)
    print("\n" + tab[tab.spot == "all"].round(4).to_string(index=False))
    print("\nby shot location, top-1 accuracy:")
    print(tab.pivot(index="set", columns="spot", values="top1").reindex(columns=["all"] + SPOTS).round(3).to_string())
    print("\nby shot location, average chance given to the true defender:")
    print(tab.pivot(index="set", columns="spot", values="mean_p_true").reindex(columns=["all"] + SPOTS).round(3).to_string())
    print("\nby shot location, log loss:")
    print(tab.pivot(index="set", columns="spot", values="log_loss").reindex(columns=["all"] + SPOTS).round(3).to_string())
    # where the blocker / fouler exist
    hb = L.has_block.to_numpy()[::5] == 1
    hf = L.has_foul.to_numpy()[::5] == 1
    sub = []
    for name in ["box_bio_pair", "box_bio_pair+after", "box_bio_pair+tracking", "box_bio_pair+tracking+after"]:
        for lab, m in [("blocked shots", hb), ("made + shooting foul", hf), ("neither", ~hb & ~hf)]:
            r = score(saved["p_" + name].to_numpy(), name, m)[0]
            r["subset"] = lab
            sub.append(r)
    for lab, m, col in [("blocked shots", hb, "is_blocker"), ("made + shooting foul", hf, "is_fouler")]:
        r = score(np.clip(L[col].to_numpy().astype(float), 1e-3, 1), "the named man alone, chance 1", m)[0]
        r["subset"] = lab
        sub.append(r)
    sub = pd.DataFrame(sub)
    print("\nshots with a blocker or a fouler:")
    print(sub[["subset", "set", "shots", "top1", "mean_p_true", "log_loss"]].round(4).to_string(index=False))
    sub.to_csv(OUT / "q2_subsets.csv", index=False)


if __name__ == "__main__":
    main()
