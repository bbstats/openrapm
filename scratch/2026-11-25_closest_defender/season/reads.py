"""Two reads for a shooter-adjusted, defender-adjusted shot-quality model, 2014-15, after season_run.py 2015.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/reads.py

Both use the season run's held-out make predictions on the logged attempts (base make model cross-fitted by game,
then the layer held out by game): expected makes from the play-by-play only, from the play-by-play plus the
truth-free range chances, and from the play-by-play plus the true distance.

5. The shooter: makes minus expected makes per shot, shooters with 300 or more logged attempts.  How each tracks the
   true-distance version, how far each shooter moves, and the split-half repeatability (odd against even games of
   the shooter's season), twos and threes apart; differences between methods with standard errors from 1,000
   resamples of the shooters.
6. The defender, twos only: each defender's makes minus expected per two he defended, as a chance-weighted average
   with the defender chances fitted to the served counts (attempts only, no blocker), against the same number built
   from the true closest defender with the true-distance expectation.  Spread across defenders, correlation, split
   halves, and the shot-blockers' gap (a block happens only on a miss, so the true closest defender on blocked shots
   collects misses the attempt-only chances cannot see).

writes out/2015_reads_shooter.csv, out/2015_reads_defender.csv, out/2015_reads_blockers.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import CACHE, D, shots  # noqa: E402

OUT = HERE / "out"
PBP = "play-by-play only (with the truth-free prior's range chances)"
FREE = "+ recovered range chances, truth-free prior"
TRUE = "true distance"
RNG = np.random.default_rng(17)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def boot(fn, n_units, reps=1000):
    vals = [fn(RNG.integers(0, n_units, n_units)) for _ in range(reps)]
    return float(np.std(vals))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    tag = sorted(CACHE.glob("2015_*_make_preds_logged.parquet"))[-1].name.split("_make")[0]
    pr = pd.read_parquet(CACHE / f"{tag}_make_preds_logged.parquet")
    s = shots(2015)[["game_id", "action_number", "def_id", "valid", "blocker_id"] + D]
    pr = pr.merge(s, on=["game_id", "action_number"], how="left")
    for k, nm in [(PBP, "r_pbp"), (FREE, "r_free"), (TRUE, "r_true")]:
        pr[nm] = pr.made - pr[k]
    games = sorted(pr.game_id.unique())
    gno = {g: i for i, g in enumerate(games)}
    pr["half"] = pr.game_id.map(gno) % 2

    # ------------------------------------------------ 5. shooters
    rows = []
    for label, sub in [("all attempts", pr), ("twos", pr[pr.value == 2]), ("threes", pr[pr.value == 3])]:
        n = pr.groupby("shooter").size()
        keep = n[n >= 300].index
        t = sub[sub.shooter.isin(keep)]
        agg = t.groupby("shooter")[["r_pbp", "r_free", "r_true"]].mean()
        cnt = t.groupby("shooter").size()
        hh = t.groupby(["shooter", "half"])[["r_pbp", "r_free", "r_true"]].mean().unstack("half")
        hc = t.groupby(["shooter", "half"]).size().unstack("half").fillna(0)
        okh = hc.index[(hc.min(1) >= (100 if label == "all attempts" else 50))]
        hh = hh.loc[okh]
        A = agg.to_numpy()
        H0 = hh.xs(0, axis=1, level="half")[["r_pbp", "r_free", "r_true"]].to_numpy()
        H1 = hh.xs(1, axis=1, level="half")[["r_pbp", "r_free", "r_true"]].to_numpy()
        rep = [corr(H0[:, j], H1[:, j]) for j in range(3)]

        def rep_diff(idx, j):
            return corr(H0[idx, j], H1[idx, j]) - corr(H0[idx, 0], H1[idx, 0])
        move_true = A[:, 2] - A[:, 0]
        move_free = A[:, 1] - A[:, 0]
        slope = float(np.polyfit(move_free, move_true, 1)[0])
        rows.append(dict(
            shots=label, shooters=len(A), attempts=int(cnt.sum()),
            sd_pbp=A[:, 0].std(), sd_free=A[:, 1].std(), sd_true=A[:, 2].std(),
            corr_pbp_with_true=corr(A[:, 0], A[:, 2]), corr_free_with_true=corr(A[:, 1], A[:, 2]),
            corr_free_with_true_se=boot(lambda i: corr(A[i, 1], A[i, 2]) - corr(A[i, 0], A[i, 2]), len(A)),
            mean_abs_move_free=np.abs(move_free).mean(), mean_abs_move_true=np.abs(move_true).mean(),
            corr_of_moves=corr(move_free, move_true), slope_true_move_on_free_move=slope,
            shooters_in_halves=len(okh), split_half_pbp=rep[0], split_half_free=rep[1], split_half_true=rep[2],
            split_half_free_minus_pbp_se=boot(lambda i: rep_diff(i, 1), len(okh)),
            split_half_true_minus_pbp_se=boot(lambda i: rep_diff(i, 2), len(okh))))
    sh = pd.DataFrame(rows)
    sh.to_csv(OUT / "2015_reads_shooter.csv", index=False)
    print("shooters, makes minus expected per shot:")
    print(sh.round(4).T.to_string())

    # ------------------------------------------------ 6. defenders on twos
    per = pd.read_parquet(OUT / f"{tag}_per_shot.parquet",
                          columns=["game_id", "action_number"] + [f"def_p{j}" for j in range(1, 6)])
    t = pr[(pr.value == 2) & pr.valid].merge(per, on=["game_id", "action_number"], how="inner")
    t = t[(t[D].to_numpy() == t.def_id.to_numpy()[:, None]).any(1)].reset_index(drop=True)
    P = t[[f"def_p{j}" for j in range(1, 6)]].to_numpy()
    P = P / P.sum(1, keepdims=True)
    cand = t[D].to_numpy()
    long = pd.DataFrame({"defender": cand.ravel(), "w": P.ravel(), "half": np.repeat(t.half.to_numpy(), 5),
                         "r_free": np.repeat(t.r_free.to_numpy(), 5), "is_true": (cand == t.def_id.to_numpy()[:, None])
                         .ravel().astype(float), "r_true": np.repeat(t.r_true.to_numpy(), 5),
                         "made": np.repeat(t.made.to_numpy(), 5),
                         "v_free": np.repeat(((t.made - t.r_free) * (1 - t.made + t.r_free)).to_numpy(), 5),
                         "v_true": np.repeat(((t.made - t.r_true) * (1 - t.made + t.r_true)).to_numpy(), 5),
                         "blocked": np.repeat((t.blocker_id > 0).to_numpy(), 5).astype(float),
                         "is_blocker": (cand == t.blocker_id.to_numpy()[:, None]).ravel().astype(float)})

    def per_def(g):
        wp = g.w.sum()
        wt = g.is_true.sum()
        return pd.Series(dict(w_proxy=wp, n_true=wt, proxy=(g.w * g.r_free).sum() / max(wp, 1e-9),
                              truth=(g.is_true * g.r_true).sum() / max(wt, 1e-9),
                              miss_proxy=(g.w * (1 - g.made)).sum() / max(wp, 1e-9),
                              miss_true=(g.is_true * (1 - g.made)).sum() / max(wt, 1e-9),
                              blocks=g.is_blocker.sum(),
                              noise_var_proxy=(g.w ** 2 * g.v_free).sum() / max(wp, 1e-9) ** 2,
                              noise_var_true=(g.is_true * g.v_true).sum() / max(wt, 1e-9) ** 2))
    tab = long.groupby("defender").apply(per_def)
    halves = long.groupby(["defender", "half"]).apply(per_def).unstack("half")
    rows = []
    for floor_ in (200, 400):
        k = tab[(tab.w_proxy >= floor_) & (tab.n_true >= floor_)]
        kh = halves.loc[halves.index.isin(k.index)]
        okh = kh[(kh[("w_proxy", 0)] >= floor_ / 2.5) & (kh[("n_true", 0)] >= floor_ / 2.5) &
                 (kh[("w_proxy", 1)] >= floor_ / 2.5) & (kh[("n_true", 1)] >= floor_ / 2.5)]
        # spread beyond chance: the sd less the noise each defender's own shots carry (chance-weighted for the
        # proxy), and, without any noise formula, the square root of the covariance of his two halves
        cov_p = float(np.cov(okh[("proxy", 0)], okh[("proxy", 1)])[0, 1])
        cov_t = float(np.cov(okh[("truth", 0)], okh[("truth", 1)])[0, 1])
        rows.append(dict(min_twos=floor_, defenders=len(k), sd_proxy=k.proxy.std(), sd_true=k.truth.std(),
                         sd_proxy_beyond_noise=np.sqrt(max(k.proxy.var() - k.noise_var_proxy.mean(), 0)),
                         sd_true_beyond_noise=np.sqrt(max(k.truth.var() - k.noise_var_true.mean(), 0)),
                         sd_proxy_from_halves=np.sqrt(max(cov_p, 0)), sd_true_from_halves=np.sqrt(max(cov_t, 0)),
                         corr_proxy_true=corr(k.proxy, k.truth),
                         corr_se=boot(lambda i: corr(k.proxy.to_numpy()[i], k.truth.to_numpy()[i]), len(k)),
                         defenders_in_halves=len(okh),
                         split_half_proxy=corr(okh[("proxy", 0)], okh[("proxy", 1)]),
                         split_half_true=corr(okh[("truth", 0)], okh[("truth", 1)])))
    dt = pd.DataFrame(rows)
    dt.to_csv(OUT / "2015_reads_defender.csv", index=False)
    print("defenders on twos, makes minus expected per two defended:")
    print(dt.round(4).T.to_string())
    k = tab[(tab.w_proxy >= 200) & (tab.n_true >= 200)].copy()
    k["blocks_per_100"] = 100 * k.blocks / k.n_true
    k["proxy_minus_true"] = k.proxy - k.truth
    top = k.sort_values("blocks_per_100", ascending=False)
    bl = []
    for nm, g in [("top 20 by blocks per 100 twos defended", top.head(20)),
                  ("the rest", top.iloc[20:])]:
        bl.append(dict(group=nm, defenders=len(g), proxy=g.proxy.mean(), truth=g.truth.mean(),
                       proxy_minus_truth=g.proxy_minus_true.mean(),
                       proxy_minus_truth_se=g.proxy_minus_true.std() / np.sqrt(len(g)),
                       miss_rate_proxy=g.miss_proxy.mean(), miss_rate_true=g.miss_true.mean()))
    bl.append(dict(group="correlation across defenders: blocks per 100 with proxy minus truth",
                   defenders=len(k), proxy_minus_truth=corr(k.blocks_per_100, k.proxy_minus_true)))
    bl = pd.DataFrame(bl)
    bl.to_csv(OUT / "2015_reads_blockers.csv", index=False)
    print(bl.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
