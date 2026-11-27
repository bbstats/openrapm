"""Question 5 again, the defender and distance terms added the safe way.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q5b_offsets.py > out/q5b.txt

Why: in q5_make.py every column that names a player (a defender's padded make rate, a shooter's served band shares)
was handed to the tree model as an input, and even a placebo (a random one of the five) made the held-out log loss
WORSE by 0.0012 a shot: the trees overfit such columns.  Here
  - a defender (or team) term is an offset on the logit of a held-out base model, b fitted on the training games
    only by Newton steps padded toward zero by PAD shots; a proxy applies it as a mixture over the five defenders,
    sum_c p_c * sigmoid(logit + b_c);
  - a distance proxy is ONE column, the held-out predicted distance from q4_predict.py, added to the base inputs.
"""
import pickle
import numpy as np
import pandas as pd

from common import OUT
from models import PBP, encode_all_folds, fit_by_fold, logloss, shot_table


def sig(x):
    return 1 / (1 + np.exp(-x))


def main():
    J = shot_table()
    n = len(J)
    M = pd.read_parquet(OUT / "make_preds.parquet")
    P = pd.read_parquet(OUT / "proxy_chances.parquet")
    with open(OUT / "dist_features.pkl", "rb") as fh:
        DF = pickle.load(fh)
    y = J.made.to_numpy().astype(float)
    fold, game = J.fold.to_numpy(), J.game_id.to_numpy()
    zone = J.zone.to_numpy()
    cand = P.cand.to_numpy().reshape(n, 5)
    truth = J.def_id.to_numpy()
    blocker, fouler = J.blocker_id.to_numpy(), J.fouler_id.to_numpy()
    p1 = M["1 play-by-play + shooter"].to_numpy()
    p2 = M["2 + true distance"].to_numpy()
    rows, preds = [], {}

    def add(name, p, note=""):
        preds[name] = p
        rows.append(dict(version=name, log_loss=logloss(p, y), note=note))
        print(f"{name:85s} {logloss(p, y):.5f}", flush=True)

    def offsets(base, keys, w, pad, iters=8):
        """keys, w: (n, m).  Returns held-out chances, the mixture over the m columns, b fitted per fold."""
        eta = np.log(np.clip(base, 1e-6, 1 - 1e-6) / np.clip(1 - base, 1e-6, 1))
        codes, _ = pd.factorize(keys.ravel())
        codes = codes.reshape(keys.shape)
        nk = codes.max() + 1
        out = np.zeros(n)
        for k in range(5):
            tr = fold != k
            b = np.zeros(nk)
            c, ww, e, yy = codes[tr], w[tr], eta[tr], y[tr]
            for _ in range(iters):
                pm = sig(e[:, None] + b[c])
                g = np.bincount(c.ravel(), weights=(ww * (yy[:, None] - pm)).ravel(), minlength=nk)
                h = np.bincount(c.ravel(), weights=(ww * pm * (1 - pm)).ravel(), minlength=nk)
                b = b + (g - pad * 0.25 * b) / (h + pad * 0.25)
            te = fold == k
            out[te] = (w[te] * sig(eta[te][:, None] + b[codes[te]])).sum(1)
        return out

    def keyz(ids):
        return ids * 10 + zone[:, None] if ids.ndim == 2 else (ids * 10 + zone)[:, None]

    one = np.ones((n, 1))
    pre = P["p_box_bio_pair"].to_numpy().reshape(n, 5)
    trk = P["p_box_bio_pair+tracking"].to_numpy().reshape(n, 5)
    named = np.where(blocker > 0, blocker, np.where(fouler > 0, fouler, 0))
    est_named = np.where(named[:, None] > 0, (cand == named[:, None]).astype(float), pre)
    rng = np.random.default_rng(5)
    pick = cand[np.arange(n), rng.integers(0, 5, n)]

    add("1 play-by-play + shooter", p1)
    add("2 + true distance", p2)
    add("2c + every tracking field", M["2c + every tracking field (distance, shot clock, dribbles, touch time)"].to_numpy())
    for pad in [150, 400, 1000]:
        add(f"3 true distance + true defender offset, pad {pad}", offsets(p2, keyz(truth), one, pad))
    add("3t true distance + defending team offset, pad 150", offsets(p2, keyz(J.def_team.to_numpy()), one, 150))
    pt = preds["3t true distance + defending team offset, pad 150"]
    for pad in [400, 1000]:
        add(f"3td true distance + team offset + true defender offset, pad {pad}", offsets(pt, keyz(truth), one, pad))
    add("placebo: true distance + offset of a random one of the five, pad 400", offsets(p2, keyz(pick), one, 400))
    add("3b true defender offset, no distance, pad 400", offsets(p1, keyz(truth), one, 400))

    # proxies of identity: fit with weights, apply as a mixture.  Fitting with the chances themselves:
    def proxy_offsets(base, w_fit, w_apply, pad):
        eta = np.log(np.clip(base, 1e-6, 1 - 1e-6) / np.clip(1 - base, 1e-6, 1))
        keys = keyz(cand)
        codes, _ = pd.factorize(keys.ravel())
        codes = codes.reshape(n, 5)
        nk = codes.max() + 1
        out = np.zeros(n)
        for k in range(5):
            tr = fold != k
            b = np.zeros(nk)
            c, ww, e, yy = codes[tr], w_fit[tr], eta[tr], y[tr]
            for _ in range(8):
                pm = sig(e[:, None] + b[c])
                g = np.bincount(c.ravel(), weights=(ww * (yy[:, None] - pm)).ravel(), minlength=nk)
                h = np.bincount(c.ravel(), weights=(ww * pm * (1 - pm)).ravel(), minlength=nk)
                b = b + (g - pad * 0.25 * b) / (h + pad * 0.25)
            te = fold == k
            out[te] = (w_apply[te] * sig(eta[te][:, None] + b[codes[te]])).sum(1)
        return out

    for pad in [400, 1000]:
        add(f"5 true distance + proxy defender offset (box_bio_pair), pad {pad}", proxy_offsets(p2, pre, pre, pad))
    add("5 true distance + proxy defender offset (box_bio_pair+tracking), pad 400", proxy_offsets(p2, trk, trk, 400))
    add("5n true distance + offset fitted on blocker/fouler else proxy, applied with the proxy, pad 400",
        proxy_offsets(p2, est_named, pre, 400))
    add("5t true distance + team offset + proxy defender offset (box_bio_pair), pad 400", proxy_offsets(pt, pre, pre, 400))
    tw = np.zeros((n, 5))
    tw[np.arange(n), (cand == truth[:, None]).argmax(1)] = 1
    add("5b true distance + offset fitted on truth, applied with the proxy, pad 400", proxy_offsets(p2, tw, pre, 400))
    add("6b proxy defender offset, no distance (box_bio_pair), pad 400", proxy_offsets(p1, pre, pre, 400))

    # distance proxies as one column (the held-out predicted distance from q4_predict.py)
    loc = np.zeros(n)
    for k in range(5):
        loc[fold == k] = J.spot[fold == k].map(J[fold != k].groupby("spot").made.mean()).to_numpy()
    ones = np.ones(n)
    shooter = encode_all_folds(J.shooter.to_numpy() * 10 + zone, ones, ones, y - loc, game, fold, 50)
    X1 = J[PBP].to_numpy(np.float32)
    for key, label in [("pbp", "control: distance predicted from the play-by-play alone"),
                       ("served_log", "shooter's served band shares"),
                       ("shooter_log", "shooter's distance habit from the log"),
                       ("def_proxy_box_bio_pair", "proxy defender's distance habit"),
                       ("def_true", "TRUE defender's distance habit"),
                       ("pre_best", "every pre-result source (served, shooter habit, proxy defender)"),
                       ("pre_best_true_def", "served, shooter habit, TRUE defender")]:
        dh = DF["preds"][key][:, None].astype(np.float32)
        p = fit_by_fold(np.column_stack([X1, dh]), [shooter], y, fold, game, "binary")
        add(f"4 play-by-play + predicted distance: {label}", p)
    p4 = preds["4 play-by-play + predicted distance: every pre-result source (served, shooter habit, proxy defender)"]
    add("6 predicted distance (every pre-result source) + proxy defender offset, pad 400", proxy_offsets(p4, pre, pre, 400))
    p4t = offsets(p4, keyz(J.def_team.to_numpy()), one, 150)
    add("6t predicted distance (every pre-result source) + team offset + proxy defender offset, pad 400",
        proxy_offsets(p4t, pre, pre, 400))

    tab = pd.DataFrame(rows)
    base = tab.log_loss.iloc[0]
    full = tab[tab.version.str.startswith("3td")].log_loss.min()
    tab["gain_vs_1"] = base - tab.log_loss
    tab["share_of_true_gain"] = tab.gain_vs_1 / (base - full)
    print(f"\nthe true gain: from 1 to the best '3td' version, {base - full:.5f} a shot")
    print(tab.round(5).to_string(index=False))
    tab.to_csv(OUT / "q5b_make.csv", index=False)

    def paired(a, b):
        def ll(p):
            p = np.clip(p, 1e-9, 1 - 1e-9)
            return -(y * np.log(p) + (1 - y) * np.log(1 - p))
        d = pd.Series(ll(preds[a]) - ll(preds[b])).groupby(game).agg(["sum", "size"])
        mean = d["sum"].sum() / d["size"].sum()
        se = np.sqrt(len(d) / (len(d) - 1) * np.sum((d["sum"] - mean * d["size"]) ** 2)) / d["size"].sum()
        return mean, se
    print("\ngains, log loss a shot, game-clustered standard errors:")
    pairs = [("1 play-by-play + shooter", "2 + true distance"),
             ("2 + true distance", "3 true distance + true defender offset, pad 400"),
             ("2 + true distance", "3t true distance + defending team offset, pad 150"),
             ("3t true distance + defending team offset, pad 150", "3td true distance + team offset + true defender offset, pad 400"),
             ("2 + true distance", "placebo: true distance + offset of a random one of the five, pad 400"),
             ("2 + true distance", "5 true distance + proxy defender offset (box_bio_pair), pad 400"),
             ("3t true distance + defending team offset, pad 150", "5t true distance + team offset + proxy defender offset (box_bio_pair), pad 400"),
             ("1 play-by-play + shooter", "4 play-by-play + predicted distance: control: distance predicted from the play-by-play alone"),
             ("1 play-by-play + shooter", "4 play-by-play + predicted distance: every pre-result source (served, shooter habit, proxy defender)"),
             ("4 play-by-play + predicted distance: control: distance predicted from the play-by-play alone",
              "4 play-by-play + predicted distance: every pre-result source (served, shooter habit, proxy defender)"),
             ("4 play-by-play + predicted distance: control: distance predicted from the play-by-play alone",
              "4 play-by-play + predicted distance: served, shooter habit, TRUE defender")]
    for a, b in pairs:
        m, se = paired(a, b)
        print(f"  {a}\n     -> {b}: {m:.5f} (se {se:.5f})")


if __name__ == "__main__":
    main()
