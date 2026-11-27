"""Question 4: how much of closest-defender distance the play-by-play predicts, and what each new source adds.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q4_predict.py > out/q4_predict.txt
reads  out/long.parquet, out/proxy_chances.parquet, data/tracking/shotlog_agent_ptshot_2015/
writes out/dist_features.parquet (the held-out distance predictions and habit columns, per fold), out/q4_*.csv

Every model is held out by game (5 folds, the same folds as question 2).  Habits (a defender's or a shooter's mean
distance beyond what the play-by-play predicts) are learned from the training games only and padded toward zero by
30 shots.
"""
import pickle
import numpy as np
import pandas as pd

from common import OUT, ROOT
from models import (PBP, ZONE_NAMES, encode_all_folds, fit_by_fold, fit_oof, mlogloss, shot_table, split_half)

BANDS = ["0_2_Feet___Very_Tight", "2_4_Feet___Tight", "4_6_Feet___Open", "6__Feet___Wide_Open"]
PAD = 30


def served(window):
    """Each shooter's served season shares of his FGA by defender band, twos and threes apart."""
    parts = []
    for i, b in enumerate(BANDS):
        d = pd.read_parquet(ROOT / f"data/tracking/shotlog_agent_ptshot_2015/{window}__{b}.parquet")
        parts.append(d[["PLAYER_ID", "FGA", "FG2A", "FG3A"]].assign(band=i))
    d = pd.concat(parts)
    t = d.pivot_table(index="PLAYER_ID", columns="band", values=["FGA", "FG2A", "FG3A"], aggfunc="sum").fillna(0)
    out = pd.DataFrame(index=t.index)
    for kind in ["FGA", "FG2A", "FG3A"]:
        tot = t[kind].sum(1)
        for i in range(4):
            out[f"srv_{kind}_{i}"] = t[(kind, i)] / tot.clip(lower=1)
        out[f"srv_{kind}_n"] = tot
        out[f"srv_{kind}_meanband"] = (t[kind] * np.array([1, 3, 5, 8])).sum(1) / tot.clip(lower=1)
    return out, t


def main():
    J = shot_table()
    n = len(J)
    P = pd.read_parquet(OUT / "proxy_chances.parquet")
    assert len(P) == 5 * n
    cand = P.cand.to_numpy()
    ytrue = P.y_true.to_numpy().astype(float)
    fold, game = J.fold.to_numpy(), J.game_id.to_numpy()
    dist = J.def_dist.to_numpy()
    bandi = J.band.cat.codes.to_numpy().astype(int)
    zone = J.zone.to_numpy()
    half = (J.game_no.to_numpy() % 2)
    X0 = J[PBP].to_numpy(np.float32)
    res = []

    def report(name, pred, note=""):
        rmse = np.sqrt(np.mean((dist - pred) ** 2))
        r2 = 1 - np.mean((dist - pred) ** 2) / np.var(dist)
        res.append(dict(model=name, rmse=rmse, mae=np.mean(np.abs(dist - pred)), r2=r2, note=note))
        print(f"{name:60s} rmse {rmse:.4f}  r2 {r2:.4f}", flush=True)

    # blind and location-only
    report("overall mean (blind)", np.full(n, dist.mean()))
    spot_mean = np.zeros(n)
    for k in range(5):
        m = J[fold != k].groupby("spot").def_dist.mean()
        spot_mean[fold == k] = J.spot[fold == k].map(m).to_numpy()
    report("mean by shot location", spot_mean)
    a0 = fit_oof(X0, dist, fold, game, "regression")
    report("play-by-play only", a0)
    r = dist - a0
    # bands
    bres = []
    marg = np.zeros((n, 4))
    for k in range(5):
        f = pd.crosstab(J.spot[fold != k], bandi[fold != k], normalize="index")
        marg[fold == k] = f.reindex(J.spot[fold == k]).to_numpy()
    Pb0 = fit_oof(X0, bandi, fold, game, "multiclass", num_class=4)
    for name, Pb in [("band shares by location", marg), ("play-by-play only", Pb0)]:
        bres.append(dict(model=name, accuracy=np.mean(Pb.argmax(1) == bandi), log_loss=mlogloss(Pb, bandi)))
    bres.insert(0, dict(model="blind: overall shares", accuracy=np.mean(bandi == np.bincount(bandi).argmax()),
                        log_loss=mlogloss(np.tile(np.bincount(bandi) / n, (n, 1)), bandi)))

    # ---- (a) defender habits: split-half reliability, truth and proxies
    rel = []
    s5 = np.repeat(np.arange(n), 5)
    rng = np.random.default_rng(1)
    pick = cand.reshape(n, 5)[np.arange(n), rng.integers(0, 5, n)]
    from models import team_removed
    for rl, rr in [("against the league", r), ("against his own team's defenders", team_removed(J, r))]:
        for z in [None, 0, 1, 2]:
            zl = "all zones" if z is None else ZONE_NAMES[z]
            m = np.ones(n, bool) if z is None else zone == z
            key = J.def_id.to_numpy()
            rel.append(dict(measured=rl, who="defender, true closest", zone=zl,
                            **split_half(key[m], rr[m], np.ones(m.sum()), half[m], 30)))
            for pc in ["p_box_bio_pair", "p_box_bio_pair+tracking"]:
                ml = m[s5]
                w = P[pc].to_numpy()
                rel.append(dict(measured=rl, who=f"defender, proxy chances {pc[2:]}", zone=zl,
                                **split_half(cand[ml], rr[s5][ml], w[ml], half[s5][ml], 30)))
            # placebo: a random defender among the five
            rel.append(dict(measured=rl, who="placebo: a random one of the five", zone=zl,
                            **split_half(pick[m], rr[m], np.ones(m.sum()), half[m], 30)))
            if rl == "against the league":
                rel.append(dict(measured=rl, who="shooter (the log)", zone=zl,
                                **split_half(J.shooter.to_numpy()[m], rr[m], np.ones(m.sum()), half[m], 30)))
    rel = pd.DataFrame(rel)
    print("\nsplit-half reliability of a player's mean distance beyond the play-by-play (ft), odd against even games:")
    print(rel.round(3).to_string(index=False))
    rel.to_csv(OUT / "q4_reliability.csv", index=False)

    # ---- habit columns per fold
    keyz = J.def_id.to_numpy() * 10 + zone
    one = np.ones(n)
    cols = {}
    cols["def_true"] = encode_all_folds(keyz, one, one, r, game, fold, PAD)
    ckey = cand * 10 + zone[s5]
    for pc in ["p_box_bio_pair", "p_box_bio_pair+tracking"]:
        w = P[pc].to_numpy()
        cols[f"def_proxy_truehabit_{pc[2:]}"] = encode_all_folds(ckey, ytrue, w, r, game, fold, PAD)
        cols[f"def_proxy_full_{pc[2:]}"] = encode_all_folds(ckey, w, w, r, game, fold, PAD)
    rng = np.random.default_rng(2)
    pick = cand.reshape(n, 5)[np.arange(n), rng.integers(0, 5, n)]
    cols["placebo_random_defender"] = encode_all_folds(pick * 10 + zone, one, one, r, game, fold, PAD)
    cols["shooter_log"] = encode_all_folds(J.shooter.to_numpy() * 10 + zone, one, one, r, game, fold, PAD)

    srv_log, t_log = served("logdates")
    srv_sea, _ = served("season")
    # check the served counts against the log for the same dates
    logc = J.groupby(["shooter", "band"], observed=True).size().unstack().fillna(0)
    both = logc.join(t_log["FGA"], how="inner")
    print(f"\nserved (same dates) against the log, shooters {len(both)}: log attempts {int(both[['0-2','2-4','4-6','6+']].values.sum())}, "
          f"served {int(both[[0,1,2,3]].values.sum())}; correlation of band shares "
          + ", ".join(f"{b} {np.corrcoef(both[b] / both[['0-2','2-4','4-6','6+']].sum(1), both[i] / both[[0,1,2,3]].sum(1))[0,1]:.3f}"
                      for i, b in enumerate(["0-2", "2-4", "4-6", "6+"])))
    S_log = J.shooter.map(lambda s: s).to_frame().join(srv_log, on="shooter").drop(columns="shooter").fillna(0).to_numpy(np.float32)
    S_sea = J.shooter.to_frame().join(srv_sea, on="shooter").drop(columns="shooter").fillna(0).to_numpy(np.float32)
    after = J[["made", "blocked", "fouled", "assisted", "and_one"]].to_numpy(np.float32)

    def run(name, extra_cols, Xbase=X0, note=""):
        pred = fit_by_fold(Xbase, [cols[c] for c in extra_cols], dist, fold, game, "regression")
        report(name, pred, note)
        return pred

    preds = {"pbp": a0}
    print()
    preds["def_true"] = run("+ true closest defender's habit", ["def_true"])
    run("+ placebo: a random one of the five's habit", ["placebo_random_defender"])
    for pc in ["box_bio_pair", "box_bio_pair+tracking"]:
        run(f"+ proxy defender, habits learned on truth ({pc})", [f"def_proxy_truehabit_{pc}"])
        preds[f"def_proxy_{pc}"] = run(f"+ proxy defender, habits learned on proxy ({pc})", [f"def_proxy_full_{pc}"])
    preds["shooter_log"] = run("+ shooter's habit from the log (training games)", ["shooter_log"])
    preds["served_log"] = run("+ shooter's served band shares, log dates", [], np.column_stack([X0, S_log]))
    run("+ shooter's served band shares, whole season", [], np.column_stack([X0, S_sea]))
    preds["after"] = run("+ known after the result: made, blocked, fouled, assisted, and-one", [],
                         np.column_stack([X0, after]))
    preds["pre_best"] = run("+ every pre-result source: served shares, shooter log habit, proxy defender (proxy-learned)",
                            ["shooter_log", "def_proxy_full_box_bio_pair"], np.column_stack([X0, S_log]))
    preds["pre_best_true_def"] = run("+ served shares, shooter log habit, TRUE defender habit",
                                     ["shooter_log", "def_true"], np.column_stack([X0, S_log]))
    preds["all_after"] = run("+ every pre-result source + after the result",
                             ["shooter_log", "def_proxy_full_box_bio_pair"], np.column_stack([X0, S_log, after]))

    # bands for the key versions
    for name, extra, Xb in [("+ true closest defender's habit", ["def_true"], X0),
                            ("+ served shares, shooter log habit, proxy defender", ["shooter_log", "def_proxy_full_box_bio_pair"], np.column_stack([X0, S_log])),
                            ("+ served shares, shooter log habit, TRUE defender", ["shooter_log", "def_true"], np.column_stack([X0, S_log])),
                            ("+ after the result", [], np.column_stack([X0, after]))]:
        Pb = fit_by_fold(Xb, [cols[c] for c in extra], bandi, fold, game, "multiclass", num_class=4)
        bres.append(dict(model=name, accuracy=np.mean(Pb.argmax(1) == bandi), log_loss=mlogloss(Pb, bandi)))
        print(bres[-1], flush=True)

    res = pd.DataFrame(res)
    bres = pd.DataFrame(bres)
    print("\n" + res.round(4).to_string(index=False))
    print("\nfour bands (0-2, 2-4, 4-6, 6+ ft), held out by game:")
    print(bres.round(4).to_string(index=False))
    res.to_csv(OUT / "q4_distance_models.csv", index=False)
    bres.to_csv(OUT / "q4_band_models.csv", index=False)
    # by location for the play-by-play model
    J["a0"] = a0
    J["spot_mean"] = spot_mean
    t = J.groupby("spot").apply(lambda d: pd.Series({
        "shots": len(d), "sd": d.def_dist.std(),
        "rmse_location_mean": np.sqrt(np.mean((d.def_dist - d.spot_mean) ** 2)),
        "rmse_pbp": np.sqrt(np.mean((d.def_dist - d.a0) ** 2)),
        "r2_within_location": 1 - np.mean((d.def_dist - d.a0) ** 2) / np.mean((d.def_dist - d.spot_mean) ** 2)}))
    print("\nby location, play-by-play model:")
    print(t.round(3).to_string())
    with open(OUT / "dist_features.pkl", "wb") as fh:
        pickle.dump(dict(preds=preds, cols=cols, S_log=S_log), fh)


if __name__ == "__main__":
    main()
