"""Three tiers of counts, cumulative, for the distance range, dribbles and touch time, with the site's noise simulated
(f7_noise.py's per-shot moves, same seed, so every tier sees the same served ranges).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f10_tiers.py

Tier 0, season totals: each shooter's season counts by range, twos and threes apart, with the scored game left out
(and, as a check, left in, as the site's totals would be), as inputs to the field's play-by-play prior; no solve.
Tier 1, per game: each shooter-game's counts, solved on top of the tier 0 prior.
Tier 2, per quarter: each shooter-quarter's counts (overtime together), solved on top of the tier 0 prior.
Make model as f2b_true_lgb.py: (a) 2014-15 held out by game; (b) LightGBM fitted on 2013-14, scored on 2014-15.

writes f10_tiers_make.csv, f10_tiers_place.csv, cache/tier*_*.npy
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from f2_true import cached_base, full_base  # noqa: E402
from f7_noise import perturb  # noqa: E402
from fcommon import (FIELDS, PBP, clustered_se, heldout_losses, load, oof_prior, own_counts,  # noqa: E402
                     shooter_only_losses, solve)

CACHE = HERE / "cache"
F3 = ["range", "dribbles", "touch"]
DATES = 2126


def shares(s, noisy, K, leave_game_out=True):
    """Each shot's shooter season shares of the ranges for its shot value, from the (noisy) served ranges."""
    oh = np.eye(K)[noisy]
    keys_s = [s.shooter.to_numpy(), s.value.to_numpy()]
    season = pd.DataFrame(oh).groupby(keys_s).transform("sum").to_numpy()
    if leave_game_out:
        game = pd.DataFrame(oh).groupby(keys_s + [s.game_id.to_numpy()]).transform("sum").to_numpy()
        season = season - game
    n = season.sum(1, keepdims=True)
    return np.column_stack([season / np.maximum(n, 1), np.log1p(n)])


def tiers(s, season, field, rho):
    K = len(FIELDS[field])
    cls = s[f"c_{field}"].to_numpy()
    noisy = perturb(cls, field, rho, np.random.default_rng(100 + season))
    out = {}
    for tag, lgo in (("tier0", True), ("tier0in", False)):
        path = CACHE / f"{tag}_{season}_{field}.npy"
        if not path.exists():
            if tag == "tier0in" and season != 2015:
                continue
            np.save(path, oof_prior(s, f"c_{field}", K, extra=shares(s, noisy, K, lgo)))
        out[tag] = np.load(path)
    P0 = out["tier0"]
    for tag, keys in (("tier1", ("game_id", "shooter", "value")), ("tier2", ("game_id", "shooter", "value", "quarter"))):
        path = CACHE / f"{tag}_{season}_{field}.npy"
        if not path.exists():
            np.save(path, solve(s, P0, own_counts(noisy, K), keys))
        out[tag] = np.load(path)
    return out, cls


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    rho = pd.read_csv(HERE / "f7_noise.csv").dropna(subset=["rho"]).set_index("field").rho
    S = {2014: load(2014), 2015: load(2015)}
    place = []
    for season, s in S.items():
        for f in F3:
            out, cls = tiers(s, season, f, rho[f])
            P = np.load(CACHE / f"prior_{season}_{f}.npy")
            r = dict(season=season, field=f, top1_play_by_play_prior=(P.argmax(1) == cls).mean())
            for tag, Q in out.items():
                r[f"top1_{tag}"] = (Q.argmax(1) == cls).mean()
                for k in range(Q.shape[1]):
                    s[f"{tag}_{f}_{k}"] = Q[:, k]
            place.append(r)
            print(r, flush=True)
    pd.DataFrame(place).to_csv(HERE / "f10_tiers_place.csv", index=False)

    def cols(tag, fields):
        return [f"{tag}_{f}_{k}" for f in fields for k in range(len(FIELDS[f]))]

    groups = {"range": ["range"], "dribbles": ["dribbles"], "touch": ["touch"], "all three": F3}
    sets = {"play-by-play + shooter": []}
    for g, fs in groups.items():
        for tag in ("tier0", "tier1", "tier2"):
            sets[f"{g}: {tag}"] = cols(tag, fs)
        sets[f"{g}: tier0in"] = cols("tier0in", fs)
    s15, s14 = S[2015], S[2014]
    games = s15.game_id.to_numpy()
    rows = []
    for design in ("a", "b"):
        L = {}
        for i, (name, feats) in enumerate(sets.items()):
            if design == "b" and "tier0in" in name:
                continue
            path = CACHE / f"loss_tier_{design}_{i}.npy"
            if not path.exists():
                if design == "a":
                    loss = heldout_losses(s15, cached_base(s15, 2015, f"tier_{i}", PBP + feats), None)
                else:
                    loss = shooter_only_losses(s15, full_base(s14, s15, PBP + feats, "14to15", f"tier_{i}"))
                np.save(path, loss)
            L[name] = np.load(path)
            print(f"({design}) {name}: {L[name].mean():.5f}", flush=True)
        ref = L["play-by-play + shooter"]
        for g in groups:
            below = ref
            for tag, per_date in (("tier0", 0), ("tier1", 12 if g == "all three" else len(FIELDS[g])),
                                  ("tier2", 48 if g == "all three" else 4 * len(FIELDS[g]))):
                l = L[f"{g}: {tag}"]
                added = below - l
                r = dict(design="2014-15 held out by game" if design == "a" else "fitted on 2013-14, scored on 2014-15",
                         field=g, tier=tag, gain=(ref - l).mean(), gain_se=clustered_se(ref - l, games),
                         added_gain=added.mean(), added_gain_se=clustered_se(added, games),
                         added_gain_2s=added[(s15.value == 2).to_numpy()].mean(),
                         added_gain_3s=added[(s15.value == 3).to_numpy()].mean(),
                         added_requests_per_date=per_date,
                         added_requests_14_seasons=(14 * (12 if g == "all three" else len(FIELDS[g])) if tag == "tier0"
                                                    else per_date * DATES))
                r["added_gain_per_10000_requests"] = r["added_gain"] / r["added_requests_14_seasons"] * 10000
                rows.append(r)
                below = l
            if design == "a":
                l0, li = L[f"{g}: tier0"], L[f"{g}: tier0in"]
                rows.append(dict(design="2014-15 held out by game", field=g,
                                 tier="tier0 with the scored game left IN, minus left out", gain=(ref - li).mean(),
                                 added_gain=(l0 - li).mean(), added_gain_se=clustered_se(l0 - li, games)))
    out = pd.DataFrame(rows)
    print(out.round(5).to_string(index=False))
    out.to_csv(HERE / "f10_tiers_make.csv", index=False)


if __name__ == "__main__":
    main()
