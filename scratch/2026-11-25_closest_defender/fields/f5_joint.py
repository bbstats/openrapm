"""Question 3: do the fields help each other?  Distance range, dribbles and touch time on 2014-15, counts from the log.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f5_joint.py

One joint prior per shot, fitted on the other four folds of games: P(range | play-by-play) x P(dribbles | play-by-play,
range) x P(touch | play-by-play, range, dribbles).  Then:
  separate   each field solved alone, its prior the joint prior's margin (so only the solve differs);
  joint      the shots of a shooter-quarter placed so that ALL the given fields' counts come out right at once
             (exact; a group whose count tensor is too large falls back to separate, and the share is reported);
  fed        one field's separately recovered chances as inputs to another field's prior, then solved alone;
  crossed    counts of range x dribbles cells (one request per cell), and range x touch, solved as one field.
Scored on every logged shot (top-1 and chance of the truth), then in the make model (f2b design, held out by game).

writes f5_joint.csv, f5_joint_make.csv, cache/joint_*.npy
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from f2_true import cached_base  # noqa: E402
from fcommon import (PBP, cats, clustered_se, exact_marginals, exact_multi, heldout_losses, lgb_params,  # noqa: E402
                     load, oof_prior, soft_marginals)

CACHE = HERE / "cache"
KR, KD, KT = 4, 5, 3
MAX_STATE = 400_000


def joint_prior(s):
    path = CACHE / "joint_prior_2015.npy"
    if path.exists():
        return np.load(path)
    import lightgbm as lgb
    Pr = np.load(CACHE / "prior_2015_range.npy")
    J = np.zeros((len(s), KR, KD, KT))
    for k in range(5):
        tr, te = (s.fold != k).to_numpy(), (s.fold == k).to_numpy()
        fd = PBP + ["c_range"]
        md = lgb.train(lgb_params("multiclass", KD), lgb.Dataset(s.loc[tr, fd], s.c_dribbles[tr],
                                                                  categorical_feature=cats(fd)), 250)
        ft = PBP + ["c_range", "c_dribbles"]
        mt = lgb.train(lgb_params("multiclass", KT), lgb.Dataset(s.loc[tr, ft], s.c_touch[tr],
                                                                  categorical_feature=cats(ft)), 250)
        X = s.loc[te, PBP].copy()
        for r in range(KR):
            Xr = X.assign(c_range=r)
            Pd = md.predict(Xr[fd])
            for d in range(KD):
                Pt = mt.predict(Xr.assign(c_dribbles=d)[ft])
                J[te, r, d, :] = Pr[te, r][:, None] * Pd[:, d][:, None] * Pt
        print(f"  joint prior fold {k} done", flush=True)
    J /= J.sum((1, 2, 3), keepdims=True)
    np.save(path, J)
    return J


def solve_groups(s, fn, label):
    path = CACHE / f"joint_{label}.npy"
    if path.exists():
        return np.load(path, allow_pickle=True).item()
    t0 = time.time()
    out = fn()
    np.save(path, out, allow_pickle=True)
    print(f"  {label}: {time.time() - t0:.0f} s", flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    s = load(2015)
    J = joint_prior(s)
    r_, d_, t_ = s.c_range.to_numpy(), s.c_dribbles.to_numpy(), s.c_touch.to_numpy()
    n = len(s)
    groups = list(s.groupby(["game_id", "shooter", "value", "quarter"]).indices.values())
    margins = {"range": J.sum((2, 3)), "dribbles": J.sum((1, 3)), "touch": J.sum((1, 2))}
    truth = {"range": r_, "dribbles": d_, "touch": t_}
    K = {"range": KR, "dribbles": KD, "touch": KT}

    def separate():
        out = {f: m.copy() for f, m in margins.items()}
        for idx in groups:
            for f in out:
                c = np.bincount(truth[f][idx], minlength=K[f])
                out[f][idx] = exact_marginals(margins[f][idx], c) if len(idx) > 1 else np.eye(K[f])[truth[f][idx]]
        return out

    def joint(fields):
        axes = {"range": 1, "dribbles": 2, "touch": 3}
        drop = tuple(axes[f] for f in axes if f not in fields)
        Jf = J.sum(drop) if drop else J
        Ks = [K[f] for f in fields]
        flat = Jf.reshape(n, -1)
        out = {f: margins[f].copy() for f in fields}
        fallback = np.zeros(n, bool)
        for idx in groups:
            cs = [np.bincount(truth[f][idx], minlength=K[f]) for f in fields]
            if len(idx) == 1:
                for f in fields:
                    out[f][idx] = np.eye(K[f])[truth[f][idx]]
                continue
            state = int(np.prod(np.concatenate([c + 1 for c in cs])))
            if state * len(idx) > MAX_STATE:
                fallback[idx] = True
                for f, c in zip(fields, cs):
                    out[f][idx] = exact_marginals(margins[f][idx], c)
                continue
            M = exact_multi(flat[idx], Ks, cs).reshape((len(idx),) + tuple(Ks))
            for j, f in enumerate(fields):
                out[f][idx] = M.sum(tuple(a + 1 for a in range(len(fields)) if a != j))
        out["fallback"] = fallback
        return out

    def crossed(other):
        Ko = K[other]
        Jf = J.sum(3 if other == "dribbles" else 2).reshape(n, -1)
        cell = r_ * Ko + truth[other]
        out = Jf.copy()
        for idx in groups:
            c = np.bincount(cell[idx], minlength=KR * Ko)
            out[idx] = exact_marginals(Jf[idx], c) if len(idx) > 1 else np.eye(KR * Ko)[cell[idx]]
        M = out.reshape(n, KR, Ko)
        return {"range": M.sum(2), other: M.sum(1)}

    sep = solve_groups(s, separate, "separate")
    jrd = solve_groups(s, lambda: joint(["range", "dribbles"]), "range_dribbles")
    jrt = solve_groups(s, lambda: joint(["range", "touch"]), "range_touch")
    jall = solve_groups(s, lambda: joint(["range", "dribbles", "touch"]), "range_dribbles_touch")
    xrd = solve_groups(s, lambda: crossed("dribbles"), "crossed_range_dribbles")
    xrt = solve_groups(s, lambda: crossed("touch"), "crossed_range_touch")

    def fed(target, inputs):
        label = f"fed_{target}_from_{'_'.join(inputs)}"

        def run():
            extra = np.column_stack([sep[f] for f in inputs])
            P = oof_prior(s, f"c_{target}", K[target], extra=extra)
            out = P.copy()
            for idx in groups:
                c = np.bincount(truth[target][idx], minlength=K[target])
                out[idx] = exact_marginals(P[idx], c) if len(idx) > 1 else np.eye(K[target])[truth[target][idx]]
            return {target: out, "prior": P}
        return solve_groups(s, run, label)

    frange = fed("range", ["dribbles", "touch"])
    fdrib = fed("dribbles", ["range"])
    ftouch = fed("touch", ["range"])

    rows = []

    def add(method, field, Q, note=""):
        tr = truth[field]
        rows.append(dict(method=method, field=field, top1=(Q.argmax(1) == tr).mean(),
                         chance_of_truth=Q[np.arange(n), tr].mean(), note=note))

    for f in ("range", "dribbles", "touch"):
        add("prior alone (the joint prior's margin)", f, margins[f])
        add("separate", f, sep[f])
    add("prior with recovered dribbles and touch as inputs", "range", frange["prior"])
    add("fed: recovered dribbles and touch in the prior, then solved", "range", frange["range"])
    add("fed: recovered range in the prior, then solved", "dribbles", fdrib["dribbles"])
    add("fed: recovered range in the prior, then solved", "touch", ftouch["touch"])
    for label, jj, fields in (("joint range + dribbles", jrd, ["range", "dribbles"]),
                              ("joint range + touch", jrt, ["range", "touch"]),
                              ("joint range + dribbles + touch", jall, ["range", "dribbles", "touch"])):
        for f in fields:
            add(label, f, jj[f], note=f"fallback to separate on {jj['fallback'].mean():.4f} of shots")
    for f in ("range", "dribbles"):
        add("crossed counts range x dribbles (20 cells)", f, xrd[f])
    for f in ("range", "touch"):
        add("crossed counts range x touch (12 cells)", f, xrt[f])
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    tab.to_csv(HERE / "f5_joint.csv", index=False)

    # make model: does the better placement buy anything?
    def cols(prefix, d):
        for f, Q in d.items():
            if f in ("fallback", "prior"):
                continue
            for k in range(Q.shape[1]):
                s[f"{prefix}_{f}_{k}"] = Q[:, k]
        return [f"{prefix}_{f}_{k}" for f, Q in d.items() if f not in ("fallback", "prior") for k in range(Q.shape[1])]

    sets = {"play-by-play + shooter": [],
            "separate: range + dribbles + touch": cols("sep", sep),
            "joint: range + dribbles + touch": cols("jall", jall),
            "fed: range (dribbles, touch in its prior) + dribbles, touch (range in their priors)":
                cols("fedr", {"range": frange["range"]}) + cols("fedd", {"dribbles": fdrib["dribbles"]})
                + cols("fedt", {"touch": ftouch["touch"]}),
            "crossed range x dribbles + separate touch": cols("xrd", xrd) + cols("sept", {"touch": sep["touch"]}),
            "true ranges: range, dribbles, touch": ["c_range", "c_dribbles", "c_touch"]}
    games = s.game_id.to_numpy()
    L = {}
    for i, (name, feats) in enumerate(sets.items()):
        path = CACHE / f"loss_joint_{i}.npy"
        if path.exists():
            L[name] = np.load(path)
        else:
            L[name] = heldout_losses(s, cached_base(s, 2015, f"joint_{i}", PBP + feats), None)
            np.save(path, L[name])
        print(f"  {name}: {L[name].mean():.5f}", flush=True)
    ref, sp = L["play-by-play + shooter"], L["separate: range + dribbles + touch"]
    mk = pd.DataFrame([dict(inputs=k, log_loss=v.mean(), gain=(ref - v).mean(), gain_se=clustered_se(ref - v, games),
                            gain_over_separate=(sp - v).mean(), gain_over_separate_se=clustered_se(sp - v, games))
                       for k, v in L.items()])
    print(mk.round(5).to_string(index=False))
    mk.to_csv(HERE / "f5_joint_make.csv", index=False)


if __name__ == "__main__":
    main()
