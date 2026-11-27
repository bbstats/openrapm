"""Question 1: what each tracking field is worth to a make model, with the true values.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f2_true.py

Two designs.  (a) 2014-15 held out by game, 5 folds.  (b) field coefficients fitted on 2013-14, scored on 2014-15
with the shooter term fitted on the other folds of 2014-15.  Every model: a play-by-play LightGBM logit as an offset
(nested, never fitted on the test fold), plus a ridge shooter term per shooter and shot value, plus the field inputs
in fine bins, each separately for rim shots, other twos and threes.  Standard errors clustered by game.

writes f2_true.csv (gains), f2_true_by_value.csv, cache/base_<season>_<set>.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fcommon import (PBP, PBP_NOCTX, base_logits, cats, clustered_se, cross_season_losses, heldout_losses,  # noqa: E402
                     lgb_params, load, true_encoding)

CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)


def cached_base(s, season, name, features):
    path = CACHE / f"base_{season}_{name}.npz"
    if path.exists():
        z = np.load(path)
        return {frozenset(int(c) for c in k.split("_")): z[k] for k in z.files}
    b = base_logits(s, features)
    np.savez(path, **{"_".join(str(c) for c in sorted(k)): v for k, v in b.items()})
    return b


def full_base(train_s, test_s, features, season_pair, name):
    path = CACHE / f"crossbase_{season_pair}_{name}.npy"
    if path.exists():
        return np.load(path)
    import lightgbm as lgb
    m = lgb.train(lgb_params("binary"), lgb.Dataset(train_s[features], train_s.made,
                                                    categorical_feature=cats(features)), 300)
    p = np.clip(m.predict(test_s[features]), 1e-5, 1 - 1e-5)
    z = np.log(p / (1 - p))
    np.save(path, z)
    return z


def oof_single(s, base):
    out = np.zeros(len(s))
    for k in range(5):
        m = (s.fold == k).to_numpy()
        out[m] = base[frozenset([k])][m]
    return out


def sets_for(s):
    E = {f: true_encoding(s, f) for f in ["range", "dribbles", "touch", "clock", "general"]}
    return {
        "play-by-play + shooter": None,
        "+ true distance": E["range"],
        "+ true distance + dribbles": np.column_stack([E["range"], E["dribbles"]]),
        "+ true distance + touch time": np.column_stack([E["range"], E["touch"]]),
        "+ true distance + shot clock": np.column_stack([E["range"], E["clock"]]),
        "+ true distance + catch-and-shoot / pull-up": np.column_stack([E["range"], E["general"]]),
        "+ true distance + all four other fields": np.column_stack([E[f] for f in E]),
        "+ shot clock alone (no distance)": E["clock"],
    }


def summarize(losses, s, ref_name="play-by-play + shooter", design=""):
    games = s.game_id.to_numpy()
    rows = []
    ref = losses[ref_name]
    dist = losses.get("+ true distance")
    for name, l in losses.items():
        r = dict(design=design, inputs=name, shots=len(l), log_loss=l.mean(), gain=(ref - l).mean(),
                 gain_se=clustered_se(ref - l, games))
        if dist is not None and name.startswith("+ true distance +"):
            r["gain_over_distance"] = (dist - l).mean()
            r["gain_over_distance_se"] = clustered_se(dist - l, games)
        for v in (2, 3):
            m = (s.value == v).to_numpy()
            r[f"gain_{v}s"] = (ref[m] - l[m]).mean()
            if dist is not None and name.startswith("+ true distance +"):
                r[f"gain_over_distance_{v}s"] = (dist[m] - l[m]).mean()
                r[f"gain_over_distance_{v}s_se"] = clustered_se(dist[m] - l[m], games[m])
        rows.append(r)
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    s14, s15 = load(2014), load(2015)
    print(f"2013-14 shots {len(s14)} in {s14.game_id.nunique()} games; 2014-15 {len(s15)} in {s15.game_id.nunique()}")
    rows = []

    # (a) 2014-15 held out by game
    b15 = cached_base(s15, 2015, "pbp", PBP)
    b15n = cached_base(s15, 2015, "noctx", PBP_NOCTX)
    sets = sets_for(s15)
    losses = {name: heldout_losses(s15, b15, Z) for name, Z in sets.items()}
    for name, l in losses.items():
        print(f"  (a) {name}: {l.mean():.5f}", flush=True)
    rows += summarize(losses, s15, design="2014-15 held out by game")
    clock = sets["+ shot clock alone (no distance)"]
    nl = {"play-by-play without the context + shooter": heldout_losses(s15, b15n, None),
          "+ shot clock alone, without the context": heldout_losses(s15, b15n, clock)}
    nl["play-by-play + shooter"] = losses["play-by-play + shooter"]
    nl["+ shot clock alone (no distance)"] = losses["+ shot clock alone (no distance)"]
    rows += summarize(nl, s15, ref_name="play-by-play without the context + shooter",
                      design="2014-15 held out by game, the play-by-play's own clock rebuild (context) removed")

    # (b) fitted on 2013-14, scored on 2014-15
    b14 = cached_base(s14, 2014, "pbp", PBP)
    off14 = oof_single(s14, b14)
    cb = full_base(s14, s15, PBP, "14to15", "pbp")
    sets14 = sets_for(s14)
    lossesb = {name: cross_season_losses(s14, off14, s15, cb, sets14[name], Z) for name, Z in sets.items()}
    for name, l in lossesb.items():
        print(f"  (b) {name}: {l.mean():.5f}", flush=True)
    rows += summarize(lossesb, s15, design="fitted on 2013-14, scored on 2014-15")

    # check: the fields inside the LightGBM itself (interactions allowed), shooter term on top
    feats_d = PBP + ["def_dist"]
    feats_all = PBP + ["def_dist", "dribbles", "touch_time", "shot_clock", "c_general"]
    bd = cached_base(s15, 2015, "lgb_dist", feats_d)
    ba = cached_base(s15, 2015, "lgb_all", feats_all)
    ll = {"play-by-play + shooter": losses["play-by-play + shooter"],
          "LightGBM with true distance, + shooter": heldout_losses(s15, bd, None),
          "LightGBM with true distance and all four fields, + shooter": heldout_losses(s15, ba, None)}
    rows += summarize(ll, s15, design="check: fields inside the LightGBM, 2014-15 held out by game")

    out = pd.DataFrame(rows)
    print(out.round(5).to_string(index=False))
    out.to_csv(HERE / "f2_true.csv", index=False)


if __name__ == "__main__":
    main()
