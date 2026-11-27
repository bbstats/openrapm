"""Question 1, main design: the fields inside the LightGBM make model (so they may interact with each other and with
the shot's location), a ridge shooter term on top.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f2b_true_lgb.py

(a) 2014-15 held out by game: the LightGBM is fitted without the test fold (and, for the rows the shooter term is
fitted on, without their own fold too); the shooter term on the other four folds.  (b) the LightGBM fitted on all of
2013-14, scored on 2014-15, the shooter term fitted on the other four folds of 2014-15.

writes f2b_true_lgb.csv, cache/loss_true_<design>_<set>.npy
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from f2_true import cached_base, full_base, summarize  # noqa: E402
from fcommon import PBP, PBP_NOCTX, heldout_losses, load, shooter_only_losses  # noqa: E402

CACHE = HERE / "cache"
RAW = {"distance": ["def_dist"], "dribbles": ["dribbles"], "touch": ["touch_time"], "clock": ["shot_clock"],
       "general": ["c_general"]}
SETS = {
    "play-by-play + shooter": [],
    "+ true distance": RAW["distance"],
    "+ true distance + dribbles": RAW["distance"] + RAW["dribbles"],
    "+ true distance + touch time": RAW["distance"] + RAW["touch"],
    "+ true distance + shot clock": RAW["distance"] + RAW["clock"],
    "+ true distance + catch-and-shoot / pull-up": RAW["distance"] + RAW["general"],
    "+ true distance + all four other fields": sum(RAW.values(), []),
    "+ true distance's range, dribbles' range, touch's range, clock's range, catch/pull (the site's ranges only)":
        ["c_range", "c_dribbles", "c_touch", "c_clock", "c_general"],
    "+ true distance's range only": ["c_range"],
    "+ shot clock alone (no distance)": RAW["clock"],
    "+ true distance + touch time, a logged 0 treated as unknown": RAW["distance"] + ["touch_nz"],
    "+ true distance + all four other fields, a logged 0 touch treated as unknown":
        RAW["distance"] + RAW["dribbles"] + ["touch_nz"] + RAW["clock"] + RAW["general"],
    "+ true distance + dribbles' range": RAW["distance"] + ["c_dribbles"],
    "+ true distance + touch's range": RAW["distance"] + ["c_touch"],
    "+ true distance + shot clock's range": RAW["distance"] + ["c_clock"],
    "+ true distance + all four other fields' ranges": RAW["distance"] + ["c_dribbles", "c_touch", "c_clock",
                                                                          "c_general"],
}
SHORT = {name: f"s{i}" for i, name in enumerate(SETS)}


def losses_a(s, name, feats, base_feats=PBP):
    path = CACHE / f"loss_true_a_{SHORT[name]}{'_noctx' if base_feats is PBP_NOCTX else ''}.npy"
    if path.exists():
        return np.load(path)
    tag = f"lgbset_{SHORT[name]}{'_noctx' if base_feats is PBP_NOCTX else ''}"
    b = cached_base(s, 2015, tag, base_feats + feats)
    out = heldout_losses(s, b, None)
    np.save(path, out)
    return out


def losses_b(s14, s15, name, feats):
    path = CACHE / f"loss_true_b_{SHORT[name]}.npy"
    if path.exists():
        return np.load(path)
    z = full_base(s14, s15, PBP + feats, "14to15", f"lgbset_{SHORT[name]}")
    out = shooter_only_losses(s15, z)
    np.save(path, out)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    s14, s15 = load(2014), load(2015)
    rows = []
    la = {}
    for name, feats in SETS.items():
        la[name] = losses_a(s15, name, feats)
        print(f"(a) {name}: {la[name].mean():.5f}", flush=True)
    rows += summarize(la, s15, design="2014-15 held out by game")
    ln = {"play-by-play without the context + shooter": losses_a(s15, "play-by-play + shooter", [], PBP_NOCTX),
          "+ shot clock alone, without the context": losses_a(s15, "+ shot clock alone (no distance)", RAW["clock"],
                                                              PBP_NOCTX),
          "play-by-play + shooter": la["play-by-play + shooter"],
          "+ shot clock alone (no distance)": la["+ shot clock alone (no distance)"]}
    rows += summarize(ln, s15, ref_name="play-by-play without the context + shooter",
                      design="2014-15 held out by game, the play-by-play's own clock rebuild (context) removed")
    lb = {}
    for name, feats in SETS.items():
        lb[name] = losses_b(s14, s15, name, feats)
        print(f"(b) {name}: {lb[name].mean():.5f}", flush=True)
    rows += summarize(lb, s15, design="LightGBM fitted on 2013-14, scored on 2014-15")
    out = pd.DataFrame(rows)
    cols = ["design", "inputs", "log_loss", "gain", "gain_se", "gain_2s", "gain_3s", "gain_over_distance",
            "gain_over_distance_se", "gain_over_distance_2s", "gain_over_distance_2s_se", "gain_over_distance_3s",
            "gain_over_distance_3s_se"]
    print(out[cols].round(5).to_string(index=False))
    out.to_csv(HERE / "f2b_true_lgb.csv", index=False)


if __name__ == "__main__":
    main()
