"""Question 5: what the recovered bands are worth.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q5_worth.py

(a) Expected defender distance in feet from each shot's band chances (the mean distance within a band by shot
location, from the training games), against the true distance: share of variance recovered.
(b) A make model.  A play-by-play make model is fitted on the log's other games; on the scored shots its logit is
an offset, and a small logistic layer adds one set of distance inputs at a time, held out by game (5 folds).
Inputs: none; the true distance; the true band; the recovered band chances from A (attempts only); the play-by-play
band model's chances (no new information, a control); and B (makes by band, known after the result, a labeled leak).

writes q5_distance.csv, q5_make.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BANDS, PBP_FEATURES, lgb_params, load_shots, served_dates, split  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import lightgbm as lgb
    import statsmodels.api as sm
    from sklearn.model_selection import GroupKFold

    s = load_shots()
    dates = served_dates()
    train, _ = split(s, dates)
    bp = pd.read_parquet(HERE / "band_probs.parquet")
    extra = [c for c in bp.columns if any(c.startswith(k + "_") for k in ("pbp", "A", "B", "Acal", "hab", "base", "PlA",
                                                                            "J"))]
    day = s[s.date.isin(dates)].merge(bp[["game_id", "action_number", "forcedA"] + extra],
                                      on=["game_id", "action_number"])
    t = day[day.in_log].reset_index(drop=True)
    print(f"scored shots {len(t)} in {t.game_id.nunique()} games; band-prob sets: "
          f"{sorted(set(c.rsplit('_', 2)[0] for c in extra))}")

    # (a) expected distance
    sp_band = train.groupby(["spot", "band"]).def_dist.mean().unstack()
    rows = []
    truth = t.def_dist.to_numpy()
    sst = ((truth - truth.mean()) ** 2).sum()
    capped = np.minimum(truth, 12)
    sstc = ((capped - capped.mean()) ** 2).sum()
    for name in sorted(set(c.rsplit("_", 2)[0] for c in extra)):
        cols = [f"{name}_{b}" for b in BANDS]
        if not all(c in t for c in cols):
            continue
        Q = t[cols].to_numpy()
        means = sp_band.reindex(t.spot).to_numpy()
        e = (Q * means).sum(1)
        rows.append(dict(method=name, r2_distance=1 - ((truth - e) ** 2).sum() / sst,
                         r2_distance_capped_12ft=1 - ((capped - np.minimum(e, 12)) ** 2).sum() / sstc,
                         mean_abs_error_ft=np.mean(np.abs(truth - e))))
    # direct regression from the play-by-play, a control
    feats = PBP_FEATURES
    reg = lgb.train(lgb_params("regression"), lgb.Dataset(train[feats], train.def_dist), 300)
    e = reg.predict(t[feats])
    rows.append(dict(method="play-by-play regression on distance", r2_distance=1 - ((truth - e) ** 2).sum() / sst,
                     r2_distance_capped_12ft=1 - ((capped - np.minimum(e, 12)) ** 2).sum() / sstc,
                     mean_abs_error_ft=np.mean(np.abs(truth - e))))
    # true band's mean, the ceiling for a band-level estimate
    tb = np.zeros((len(t), 4))
    tb[np.arange(len(t)), t.band] = 1
    e = (tb * sp_band.reindex(t.spot).to_numpy()).sum(1)
    rows.append(dict(method="the true band (ceiling of any band estimate)", r2_distance=1 - ((truth - e) ** 2).sum() / sst,
                     r2_distance_capped_12ft=1 - ((capped - np.minimum(e, 12)) ** 2).sum() / sstc,
                     mean_abs_error_ft=np.mean(np.abs(truth - e))))
    dist = pd.DataFrame(rows)
    print(dist.round(4).to_string(index=False))
    dist.to_csv(HERE / "q5_distance.csv", index=False)

    # (b) make model
    base = lgb.train(lgb_params("binary"), lgb.Dataset(train[feats], train.made,
                                                       categorical_feature=["spot_i", "ctx_i"]), 400)
    p0 = np.clip(base.predict(t[feats]), 1e-4, 1 - 1e-4)
    off = np.log(p0 / (1 - p0))
    y = t.made.to_numpy()
    three = t.three.to_numpy()
    rim = (t.spot == "rim").to_numpy().astype(float)

    def inter(X):
        X = np.asarray(X, float)
        if X.ndim == 1:
            X = X[:, None]
        return np.column_stack([X, X * three[:, None], X * rim[:, None]])

    sets = {"play-by-play only (offset, refit intercept)": np.zeros((len(t), 0))}
    d = t.def_dist.to_numpy()
    sets["true distance"] = inter(np.column_stack([np.minimum(d, 12), np.log1p(d), np.minimum(d, 2)]))
    sets["true band"] = inter(tb[:, 1:])
    for name, label in [("pbp", "play-by-play band chances (control, no new information)"),
                        ("hab", "play-by-play + shooter habits band chances"),
                        ("A", "recovered band chances, A attempts only"),
                        ("Acal", "recovered band chances, A, noise-corrected"),
                        ("J", "recovered band chances, both sides together, A"),
                        ("PlA", "PLACEBO: band chances from served counts shuffled across games, A"),
                        ("B", "AFTER THE RESULT: recovered band chances, B with makes")]:
        cols = [f"{name}_{b}" for b in BANDS]
        if all(c in t for c in cols):
            sets[label] = inter(t[cols].to_numpy()[:, 1:])
    # every layer also gets the play-by-play band model's chances, so a gain is only what the counts add beyond
    # the play-by-play (the layer alone finds about 0.0008 in re-expressed play-by-play inputs, see the control)
    PB = inter(t[[f"pbp_{b}" for b in BANDS]].to_numpy()[:, 1:])
    sets = {("play-by-play only, with its band chances" if k.startswith("play-by-play only") else k):
            (PB if k.startswith("play-by-play only") else np.column_stack([PB, v]))
            for k, v in sets.items() if not k.startswith("play-by-play band chances")}
    gkf = GroupKFold(n_splits=5)
    rows = []
    for name, X in sets.items():
        pred = np.zeros(len(t))
        for tr, te in gkf.split(X, y, t.game_id):
            Xtr = sm.add_constant(np.column_stack([X[tr], off[tr]]), has_constant="add")
            Xte = sm.add_constant(np.column_stack([X[te], off[te]]), has_constant="add")
            m = sm.GLM(y[tr], Xtr, family=sm.families.Binomial()).fit_regularized(alpha=1e-4, L1_wt=0.0)
            pred[te] = m.predict(Xte)
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        lli = -(y * np.log(pred) + (1 - y) * np.log(1 - pred))
        if not rows:
            ll0 = lli
        diff = pd.Series(ll0 - lli).groupby(t.game_id.to_numpy()).sum()
        se = float(np.sqrt(len(diff)) * diff.std() / len(t))
        rows.append(dict(inputs=name, log_loss=lli.mean(), gain_se_by_game=se))
    mk = pd.DataFrame(rows)
    b0 = mk.log_loss.iloc[0]
    mk["gain_vs_play_by_play"] = b0 - mk.log_loss
    tg = float(mk.loc[mk.inputs == "true band", "gain_vs_play_by_play"].iloc[0])
    td = float(mk.loc[mk.inputs == "true distance", "gain_vs_play_by_play"].iloc[0])
    mk["share_of_true_band_gain"] = mk.gain_vs_play_by_play / tg
    mk["share_of_true_distance_gain"] = mk.gain_vs_play_by_play / td
    # standard error of each gain: per-shot loss differences, clustered by game
    print(mk.round(5).to_string(index=False))
    mk.to_csv(HERE / "q5_make.csv", index=False)

    # which measurement predicts the make better where they differ?  On the shots whose served band is forced, the
    # served band is known per shot: the same layer with the log's band, then with the served band
    f = t.forcedA.to_numpy()
    sb = t[[f"A_{b}" for b in BANDS]].to_numpy().argmax(1)
    print(f"forced shots {f.sum()}; served band = log band on {(sb[f] == t.band.to_numpy()[f]).mean():.3f}")
    alt = []
    for name, bands in [("none", None), ("log band", t.band.to_numpy()), ("served band", sb)]:
        if bands is None:
            X = np.zeros((len(t), 0))
        else:
            oh = np.zeros((len(t), 4))
            oh[np.arange(len(t)), bands] = 1
            X = inter(oh[:, 1:])
        Xf, yf, of, gf = X[f], y[f], off[f], t.game_id.to_numpy()[f]
        pred = np.zeros(f.sum())
        for tr, te in gkf.split(Xf, yf, gf):
            Xtr = sm.add_constant(np.column_stack([Xf[tr], of[tr]]), has_constant="add")
            Xte = sm.add_constant(np.column_stack([Xf[te], of[te]]), has_constant="add")
            m = sm.GLM(yf[tr], Xtr, family=sm.families.Binomial()).fit_regularized(alpha=1e-4, L1_wt=0.0)
            pred[te] = m.predict(Xte)
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        lli = -(yf * np.log(pred) + (1 - yf) * np.log(1 - pred))
        if bands is None:
            l0 = lli
        dd = pd.Series(l0 - lli).groupby(gf).sum()
        alt.append(dict(on_forced_shots=name, shots=int(f.sum()), log_loss=lli.mean(), gain=float((l0 - lli).mean()),
                        gain_se_by_game=float(np.sqrt(len(dd)) * dd.std() / f.sum())))
    alt = pd.DataFrame(alt)
    print(alt.round(5).to_string(index=False))
    alt.to_csv(HERE / "q5_forced_served_vs_log.csv", index=False)


if __name__ == "__main__":
    main()
