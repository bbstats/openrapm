"""Question 6: is a defender adjustment to make percentage recoverable, with the truth and with proxy chances?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q6_defender.py > out/q6.txt
reads  out/make_preds.parquet (held-out make chances), out/proxy_chances.parquet;  writes out/q6_*.csv

Residual = made minus the held-out chance from (a) the play-by-play model with the shooter term ("after location")
or (b) the same plus the true distance ("after location and distance").  A defender's number is his mean residual,
in make-percentage points.  Spread across defenders: the split-half covariance (odd against even games), whose square
root is the spread with the sampling noise taken out.
"""
import numpy as np
import pandas as pd

from common import OUT, bio, box_lines
from models import shot_table, split_half

pd.set_option("display.width", 220)


def main():
    J = shot_table()
    n = len(J)
    M = pd.read_parquet(OUT / "make_preds.parquet")
    P = pd.read_parquet(OUT / "proxy_chances.parquet")
    cand = P.cand.to_numpy()
    y = J.made.to_numpy().astype(float)
    half = J.game_no.to_numpy() % 2
    s5 = np.repeat(np.arange(n), 5)
    value = J.value.to_numpy()
    base = {"after location": M["1 play-by-play + shooter"].to_numpy(),
            "after location and distance": M["2 + true distance"].to_numpy()}
    blocker = J.blocker_id.to_numpy()
    fouler = J.fouler_id.to_numpy()
    truth = J.def_id.to_numpy()
    # the owner's scheme: blocker on blocked, fouler on fouled makes, else the proxy chances
    named = np.where(blocker > 0, blocker, np.where(fouler > 0, fouler, 0))
    rows = []
    for bl, p in base.items():
        r = y - p
        for v, vl in [(2, "twos"), (3, "threes")]:
            m = value == v
            ml = m[s5]
            rows.append(dict(base=bl, shots=vl, assignment="true closest defender",
                             **split_half(truth[m], r[m], np.ones(m.sum()), half[m], 50)))
            alt = np.where(blocker > 0, blocker, truth)
            rows.append(dict(base=bl, shots=vl, assignment="truth, but the blocker on blocked shots",
                             **split_half(alt[m], r[m], np.ones(m.sum()), half[m], 50)))
            for pc in ["box_bio_pair", "box_bio_pair+tracking", "box_bio_pair+after"]:
                w = P["p_" + pc].to_numpy()
                rows.append(dict(base=bl, shots=vl, assignment=f"proxy chances {pc}",
                                 **split_half(cand[ml], r[s5][ml], w[ml], half[s5][ml], 50)))
            w = P["p_box_bio_pair"].to_numpy().copy()
            hasn = named[s5] > 0
            w[hasn] = (cand[hasn] == named[s5][hasn]).astype(float)
            rows.append(dict(base=bl, shots=vl, assignment="blocker / fouler when known, else proxy box_bio_pair",
                             **split_half(cand[ml], r[s5][ml], w[ml], half[s5][ml], 50)))
            rng = np.random.default_rng(4)
            pick = cand.reshape(n, 5)[np.arange(n), rng.integers(0, 5, n)]
            rows.append(dict(base=bl, shots=vl, assignment="placebo: a random one of the five",
                             **split_half(pick[m], r[m], np.ones(m.sum()), half[m], 50)))
    t = pd.DataFrame(rows)
    for c in ["true_sd", "observed_sd"]:
        t[c] = 100 * t[c]
    print("defender make-percentage allowed beyond the model, in percentage points; split by odd and even games, "
          "defenders with 50+ shots (or 50+ chance-weighted shots) in each half")
    print(t.round(3).to_string(index=False))
    t.to_csv(OUT / "q6_spread.csv", index=False)

    # ---- the trap: how assignments that use the result move shot-blockers
    r = y - base["after location and distance"]
    b = box_lines().groupby("pid")[["min", "blk"]].sum()
    blk36 = 36 * b.blk / b["min"].clip(lower=1)

    def per_def(ids, w, rr):
        df = pd.DataFrame({"d": ids, "w": w, "v": w * rr})
        g = df.groupby("d")[["w", "v"]].sum()
        return g.v / g.w, g.w

    tm, tn = per_def(truth, np.ones(n), r)
    alt_m, _ = per_def(np.where(blocker > 0, blocker, truth), np.ones(n), r)
    out = pd.DataFrame({"truth": tm, "n": tn, "blocker_swap": alt_m})
    for pc in ["box_bio_pair", "box_bio_pair+after"]:
        out["proxy_" + pc] = per_def(cand, P["p_" + pc].to_numpy(), r[s5])[0]
    w = P["p_box_bio_pair"].to_numpy().copy()
    hasn = named[s5] > 0
    w[hasn] = (cand[hasn] == named[s5][hasn]).astype(float)
    out["named_else_proxy"] = per_def(cand, w, r[s5])[0]
    out["blk36"] = out.index.map(blk36)
    big = out[out.n >= 300].copy()
    big["blk_tier"] = pd.qcut(big.blk36, 5, labels=["lowest fifth", "2", "3", "4", "highest fifth"])
    cols = ["truth", "blocker_swap", "proxy_box_bio_pair", "proxy_box_bio_pair+after", "named_else_proxy"]
    tab = (100 * big.groupby("blk_tier", observed=True)[cols].mean()).round(2)
    tab["defenders"] = big.groupby("blk_tier", observed=True).size()
    print("\nmean make-percentage allowed beyond location and distance (points), defenders with 300+ shots as the "
          "true closest, by their season blocks per 36:")
    print(tab.to_string())
    for c in cols[1:]:
        d = big[c] - big.truth
        slope = np.polyfit(big.blk36, d, 1)[0]
        print(f"  {c}: correlation with truth {np.corrcoef(big[c], big.truth)[0, 1]:.3f}; error against truth per "
              f"block per 36: {100 * slope:.2f} points; mean error, top fifth by blocks {100 * d[big.blk_tier == 'highest fifth'].mean():.2f}")
    bb = bio()
    top = big.sort_values("blk36", ascending=False).head(12)
    print("\nthe 12 biggest shot-blockers (300+ shots as the true closest):")
    print((top[["n", "blk36"] + cols]).assign(**{c: 100 * top[c] for c in cols}).round(2).to_string())
    big.to_csv(OUT / "q6_defenders.csv")

    # ---- a joint treatment: the defender's identity estimated with the result (EM over the five)
    prior = P["p_box_bio_pair"].to_numpy().reshape(n, 5)
    C = cand.reshape(n, 5)
    codes, uniq = pd.factorize(cand)
    codes = codes.reshape(n, 5)
    nd = len(uniq)
    lp = np.log(np.clip(base["after location and distance"], 1e-6, 1 - 1e-6) /
                np.clip(1 - base["after location and distance"], 1e-6, 1))
    isblk = blocker > 0
    blk_is_c = (C == blocker[:, None])
    pad = 150

    def em(use_block, iters=30, use_make=True):
        bd = np.zeros(nd)
        beta = np.full(nd, isblk.mean())
        a = 0.69                           # P(the blocker is the closest | blocked), from 2014-15 truth
        for _ in range(iters):
            eta = lp[:, None] + bd[codes]
            pm = 1 / (1 + np.exp(-eta))
            like = np.where(y[:, None] == 1, pm, 1 - pm) if use_make else np.ones((n, 5))
            if use_block:
                lb = np.where(isblk[:, None], beta[codes] * np.where(blk_is_c, a, (1 - a) / 4), 1 - beta[codes])
                like = like * lb
            q = prior * like
            q = q / q.sum(1, keepdims=True)
            g = np.bincount(codes.ravel(), weights=(q * (y[:, None] - pm)).ravel(), minlength=nd)
            h = np.bincount(codes.ravel(), weights=(q * pm * (1 - pm)).ravel(), minlength=nd)
            bd = bd + (g - pad * 0.25 * bd) / (h + pad * 0.25)
            if use_block:
                beta = (np.bincount(codes.ravel(), weights=(q * isblk[:, None]).ravel(), minlength=nd) + 1) / \
                       (np.bincount(codes.ravel(), weights=q.ravel(), minlength=nd) + 20)
        return pd.Series(bd, index=uniq), q

    # truth on the same logit scale
    tcodes = pd.Series(truth).map(pd.Series(np.arange(nd), index=uniq)).to_numpy()
    bt = np.zeros(nd)
    for _ in range(10):
        pm = 1 / (1 + np.exp(-(lp + bt[tcodes])))
        g = np.bincount(tcodes, weights=y - pm, minlength=nd)
        h = np.bincount(tcodes, weights=pm * (1 - pm), minlength=nd)
        bt = bt + (g - pad * 0.25 * bt) / (h + pad * 0.25)
    bt = pd.Series(bt, index=uniq)

    def naive(w):
        bd = np.zeros(nd)
        for _ in range(10):
            pm = 1 / (1 + np.exp(-(lp[:, None] + bd[codes])))
            g = np.bincount(codes.ravel(), weights=(w * (y[:, None] - pm)).ravel(), minlength=nd)
            h = np.bincount(codes.ravel(), weights=(w * pm * (1 - pm)).ravel(), minlength=nd)
            bd = bd + (g - pad * 0.25 * bd) / (h + pad * 0.25)
        return pd.Series(bd, index=uniq)

    est = {"proxy chances before the result (box_bio_pair)": naive(prior),
           "proxy chances after the result (box_bio_pair+after)": naive(P["p_box_bio_pair+after"].to_numpy().reshape(n, 5)),
           "blocker / fouler when known, else proxy": naive(w.reshape(n, 5)),
           "joint: identity estimated with the make and the block": em(True)[0],
           "joint: identity estimated with the make only": em(False)[0],
           "joint: identity estimated with the block only (blocked shots toward the blocker, unblocked shots away "
           "from shot-blockers)": em(True, use_make=False)[0]}
    keep = big.index
    print("\ndefender terms on the logit scale (padded 150 shots), defenders with 300+ true shots: against the truth's")
    rows = []
    for k, e in est.items():
        e = e.reindex(keep)
        t_ = bt.reindex(keep)
        d = e - t_
        rows.append(dict(estimate=k, corr_with_truth=np.corrcoef(e, t_)[0, 1], sd_estimate=e.std(), sd_truth=t_.std(),
                         slope_on_truth=np.polyfit(t_, e, 1)[0],
                         error_per_block36=np.polyfit(big.blk36.reindex(keep), d, 1)[0],
                         mean_error_top_blockers=d[big.blk_tier == "highest fifth"].mean()))
    em_t = pd.DataFrame(rows)
    print(em_t.round(4).to_string(index=False))
    em_t.to_csv(OUT / "q6_joint.csv", index=False)


if __name__ == "__main__":
    main()
