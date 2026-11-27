"""Question 5: the make model's log loss a shot, held out by game, with the truth and with each proxy.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q5_make.py > out/q5.txt
reads  out/proxy_chances.parquet, out/dist_features.pkl;  writes out/make_preds.parquet, out/q5_make.csv

Every version has the same play-by-play inputs and the same shooter term (his make rate by zone beyond the location's,
from training games, padded by 50 shots).  The defender term is the defender's make rate allowed beyond what the
version's own inputs predict, by zone, from training games, padded toward zero by PAD shots.
"""
import pickle
import numpy as np
import pandas as pd

from common import OUT
from models import PBP, encode_all_folds, fit_by_fold, logloss, shot_table

PAD = 150


def main():
    J = shot_table()
    n = len(J)
    P = pd.read_parquet(OUT / "proxy_chances.parquet")
    with open(OUT / "dist_features.pkl", "rb") as fh:
        D = pickle.load(fh)
    cols, S_log = D["cols"], D["S_log"]
    cand = P.cand.to_numpy()
    ytrue = P.y_true.to_numpy().astype(float)
    fold, game = J.fold.to_numpy(), J.game_id.to_numpy()
    y = J.made.to_numpy().astype(float)
    zone = J.zone.to_numpy()
    s5 = np.repeat(np.arange(n), 5)
    one = np.ones(n)
    # shooter term: make beyond the location's average, training games only
    loc = np.zeros(n)
    for k in range(5):
        loc[fold == k] = J.spot[fold == k].map(J[fold != k].groupby("spot").made.mean()).to_numpy()
    shooter = encode_all_folds(J.shooter.to_numpy() * 10 + zone, one, one, y - loc, game, fold, 50)
    X1 = J[PBP].to_numpy(np.float32)
    dist = J.def_dist.to_numpy()[:, None].astype(np.float32)
    band = J.band.cat.codes.to_numpy()[:, None].astype(np.float32)
    trk = J[["def_dist", "shot_clock", "dribbles", "touch_time"]].to_numpy(np.float32)
    rows, preds = [], {}

    def run(name, X, extra, note=""):
        p = fit_by_fold(X, extra, y, fold, game, "binary")
        preds[name] = p
        rows.append(dict(version=name, log_loss=logloss(p, y), note=note))
        print(f"{name:75s} {logloss(p, y):.5f}", flush=True)
        return p

    def defender_term(resid, w_est, w_apply, key="cand"):
        if key == "true":
            return encode_all_folds(J.def_id.to_numpy() * 10 + zone, one, one, resid, game, fold, PAD)
        return encode_all_folds(cand * 10 + zone[s5], w_est, w_apply, resid, game, fold, PAD)

    rows.append(dict(version="blind: the league's make rate", log_loss=logloss(np.full(n, y.mean()), y)))
    p1 = run("1 play-by-play + shooter", X1, [shooter])
    p2 = run("2 + true distance", np.column_stack([X1, dist]), [shooter])
    run("2b + true band only (0-2, 2-4, 4-6, 6+)", np.column_stack([X1, band]), [shooter])
    run("2c + every tracking field (distance, shot clock, dribbles, touch time)", np.column_stack([X1, trk]), [shooter])
    t_true2 = defender_term(y - p2, None, None, "true")
    p3 = run("3 + true distance + true defender term", np.column_stack([X1, dist]), [shooter, t_true2])
    t_true1 = defender_term(y - p1, None, None, "true")
    run("3b + true defender term, no distance", X1, [shooter, t_true1])
    # distance proxies (pre-result)
    run("4a + shooter's served band shares (log dates)", np.column_stack([X1, S_log]), [shooter])
    run("4b + shooter's distance habit from the log", X1, [shooter, cols["shooter_log"]])
    run("4c + proxy defender's distance habit (proxy-learned)", X1, [shooter, cols["def_proxy_full_box_bio_pair"]])
    run("4d + TRUE defender's distance habit", X1, [shooter, cols["def_true"]])
    p4 = run("4 + every pre-result distance proxy (4a + 4b + 4c)", np.column_stack([X1, S_log]),
             [shooter, cols["shooter_log"], cols["def_proxy_full_box_bio_pair"]])
    # defender make terms with proxy identity
    for pc in ["box_bio_pair", "box_bio_pair+tracking", "box_bio_pair+after"]:
        w = P["p_" + pc].to_numpy()
        tp2 = defender_term(y - p2, w, w)
        run(f"5 true distance + proxy defender term ({pc})", np.column_stack([X1, dist]), [shooter, tp2],
            "after-result chances: leak" if "after" in pc else "")
    w = P["p_box_bio_pair"].to_numpy()
    tpt = defender_term(y - p2, ytrue, w)
    run("5b true distance + defender term learned on truth, applied with proxy chances", np.column_stack([X1, dist]),
        [shooter, tpt])
    tp4 = defender_term(y - p4, w, w)
    run("6 every pre-result distance proxy + proxy defender term (box_bio_pair)", np.column_stack([X1, S_log]),
        [shooter, cols["shooter_log"], cols["def_proxy_full_box_bio_pair"], tp4])
    tp1 = defender_term(y - p1, w, w)
    run("6b proxy defender term only, no distance (box_bio_pair)", X1, [shooter, tp1])
    # placebo: the defender term from a random one of the five
    rng = np.random.default_rng(3)
    pick = cand.reshape(n, 5)[np.arange(n), rng.integers(0, 5, n)]
    tpl = encode_all_folds(pick * 10 + zone, one, one, y - p2, game, fold, PAD)
    run("placebo: true distance + defender term of a random one of the five", np.column_stack([X1, dist]), [shooter, tpl])

    tab = pd.DataFrame(rows)
    base = tab.loc[tab.version.str.startswith("1 "), "log_loss"].iloc[0]
    full = tab.loc[tab.version.str.startswith("3 "), "log_loss"].iloc[0]
    tab["gain_vs_1"] = base - tab.log_loss
    tab["share_of_true_gain"] = tab.gain_vs_1 / (base - full)
    print("\n" + tab.round(5).to_string(index=False))
    # per-shot standard error of the gain for key pairs (paired by game)
    def paired(a, b):
        la = -(y * np.log(np.clip(preds[a], 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - preds[a], 1e-9, 1)))
        lb = -(y * np.log(np.clip(preds[b], 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - preds[b], 1e-9, 1)))
        g = pd.Series(la - lb).groupby(game).agg(["sum", "size"])
        mean = g["sum"].sum() / g["size"].sum()
        se = np.sqrt(len(g) / (len(g) - 1) * np.sum((g["sum"] - mean * g["size"]) ** 2)) / g["size"].sum()
        return mean, se
    print("\ngains in log loss a shot with game-clustered standard errors:")
    for a, b in [("1 play-by-play + shooter", "2 + true distance"),
                 ("2 + true distance", "3 + true distance + true defender term"),
                 ("1 play-by-play + shooter", "4 + every pre-result distance proxy (4a + 4b + 4c)"),
                 ("1 play-by-play + shooter", "4a + shooter's served band shares (log dates)"),
                 ("1 play-by-play + shooter", "4c + proxy defender's distance habit (proxy-learned)"),
                 ("2 + true distance", "5 true distance + proxy defender term (box_bio_pair)"),
                 ("2 + true distance", "placebo: true distance + defender term of a random one of the five"),
                 ("1 play-by-play + shooter", "6 every pre-result distance proxy + proxy defender term (box_bio_pair)")]:
        m, se = paired(a, b)
        print(f"  {a}  ->  {b}: {m:.5f} (se {se:.5f})")
    tab.to_csv(OUT / "q5_make.csv", index=False)
    pd.DataFrame({k: v for k, v in preds.items()}).to_parquet(OUT / "make_preds.parquet", index=False)


if __name__ == "__main__":
    main()
