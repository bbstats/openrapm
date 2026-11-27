"""Stage 1: the per-quarter solve on the 10 complete dates of 2014-15, scored against the complete shot log.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/stage1.py

1. The range: three priors that start the solve (trained on the 2014-15 log's other dates; trained on 2013-14's log;
   truth-free from the served counts alone, two ways), each placed per quarter given the served counts, attempts only.
   Scored on every logged attempt of the 10 dates: range right, chance of the true range, log loss, raw and with the
   noise correction (a served-range-to-log-range table from the forced shots of the OTHER dates, a scoring device: the
   served counts and the log are two processings of the same tracking).
2. Whether the forced shots are a skewed sample, and whether the repeat corrects it.
3. The closest defender: the box_bio prior trained on 2014-15's other dates and on 2013-14 only, fitted per quarter
   to the served defender counts.
4. The make-model test: on the logged attempts (true range and distance in the same table), and on every attempt with
   the truth-free sets only (the path a season without a log takes).
Placebo everywhere: each quarter's counts moved to the next quarter of the same game (q1 takes q4's).

writes out/stage1_*.csv and out/stage1.log (stdout)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import BANDS, K, SHARED, Groups, clustered_se, date_counts, shots  # noqa: E402
from bands import em_model, em_table, fit_truth  # noqa: E402
import defender as dfn  # noqa: E402
from make import base_logit, chances_inputs, distance_inputs, inter, layer  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
DATES = ["2014-10-29", "2014-11-15", "2014-11-28", "2014-12-12", "2014-12-23", "2015-01-05", "2015-01-16",
         "2015-01-28", "2015-02-11", "2015-02-27"]


def shift_quarters(t: pd.DataFrame) -> pd.DataFrame:
    """Placebo: each quarter's counts moved to the next quarter of the same date (q4's to q1); overtime kept."""
    t = t.copy()
    q = t.qkey.str.rsplit("|", n=1)
    num = q.str[1].str.extract(r"q(\d)")[0]
    moved = num.notna()
    t.loc[moved, "qkey"] = q.str[0][moved] + "|q" + (num[moved].astype(int) % 4 + 1).astype(str)
    return t


def noise_tables(day, forced, served_band, truth, lg):
    """Per date: the served-to-log table (5 x 4, by shot value) from the forced logged shots of the other dates."""
    C = {}
    for d in DATES:
        for v in (2, 3):
            src = forced & lg & (day.date != d).to_numpy() & (day.value == v).to_numpy()
            M = np.ones((K, 4))
            np.add.at(M, (served_band[src], truth[src]), 1)
            C[(d, v)] = M / M.sum(1, keepdims=True)
    return C


def corrected(Q, day, C):
    out = np.zeros((len(Q), 4))
    for (d, v), M in C.items():
        m = ((day.date == d) & (day.value == v)).to_numpy()
        out[m] = Q[m] @ M
    return out


def four(Q):
    q = np.asarray(Q)[:, :4]
    return q / np.clip(q.sum(1, keepdims=True), 1e-12, None)


def per_shot(Q4, truth, mask):
    pt = np.clip(Q4[mask, truth[mask]], 1e-6, 1)
    return dict(top1=(Q4[mask].argmax(1) == truth[mask]).astype(float), chance=pt, ll=-np.log(pt))


def table(res: dict, ref: str, games) -> pd.DataFrame:
    rows = []
    for name, r in res.items():
        row = dict(method=name, shots=len(r["top1"]))
        for m in ("top1", "chance", "ll"):
            row[m] = r[m].mean()
            row[f"{m}_se"] = clustered_se(r[m] - r[m].mean(), games) if True else np.nan
            if name != ref:
                d = r[m] - res[ref][m]
                row[f"{m}_minus_ref"] = d.mean()
                row[f"{m}_minus_ref_se"] = clustered_se(d, games)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    T0 = time.time()
    s15 = shots(2015)
    s14 = shots(2014)
    print(f"2014-15 attempts {len(s15)}, logged {s15.in_log.sum()}; 2013-14 attempts {len(s14)}, logged "
          f"{s14.in_log.sum()}  [{time.time() - T0:.0f}s]", flush=True)
    day = s15[s15.date.isin(DATES)].reset_index(drop=True)
    test_games = set(day.game_id)
    train15 = s15[~s15.game_id.isin(test_games) & ~s15.date.isin(DATES)]
    lg = day.in_log.to_numpy()
    truth = day.band.to_numpy()
    games = day.game_id.to_numpy()
    old = pd.read_parquet(SHARED / "shotlog_2015_joined.parquet", columns=["game_id", "action_number", "shooter"])
    old_keys = set(zip(old.game_id.astype(str), old.action_number.astype(int)))
    in_old = np.array([k in old_keys for k in zip(day.game_id.astype(str), day.action_number.astype(int))])
    old_shooters = set(old.shooter)
    print(f"dates {len(DATES)}, games {day.game_id.nunique()}, attempts {len(day)}, logged {lg.sum()} "
          f"({lg.mean():.4f}); in the old 281-shooter log {in_old.sum()}", flush=True)

    # ---------------------------------------------------------------- counts
    t0 = time.time()
    sv, de = [], []
    for d in DATES:
        a, b = date_counts(2015, d, bool((day[day.date == d].period > 4).any()))
        sv.append(a)
        de.append(b)
    sv, de = pd.concat(sv, ignore_index=True), pd.concat(de, ignore_index=True)
    print(f"counts read {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    G = Groups(day, sv)
    Gs = Groups(day, shift_quarters(sv))
    print(f"groups built {time.time() - t0:.1f}s: exact {G.n_exact}, soft {G.n_soft}, without counts {G.n_none}, "
          f"served beyond the play-by-play {G.extra_served}", flush=True)
    forced = G.forced()
    gsize = G.group_size()

    # ---------------------------------------------------------------- range priors
    priors, sols, iters = {}, {}, []
    t0 = time.time()
    priors["trained on the 2014-15 log, other dates"] = fit_truth(train15)(day)
    priors["trained on the 2013-14 log"] = fit_truth(s14)(day)
    print(f"truth-trained priors {time.time() - t0:.0f}s", flush=True)

    def tracker(label):
        def f(it, P, Q, ll, secs):
            r = dict(prior=label, iteration=it, count_loglik=ll, secs=secs)
            for nm, M in (("prior", P), ("placed", Q)):
                q4 = four(M)
                r[f"{nm}_top1"] = float((q4[lg].argmax(1) == truth[lg]).mean())
                r[f"{nm}_chance"] = float(q4[lg, truth[lg]].mean())
                for b in range(4):
                    r[f"{nm}_mean_{BANDS[b]}"] = float(q4[lg, b].mean())
            iters.append(r)
            print(f"  {label} iter {it}: count loglik {ll:.1f}, prior right {r['prior_top1']:.4f}, placed right "
                  f"{r['placed_top1']:.4f}, placed chance {r['placed_chance']:.4f} [{secs:.1f}s]", flush=True)
        return f
    t0 = time.time()
    h = em_model(day, G, iters=10, init="forced", on_iter=tracker("truth-free, model, from the forced shots"))
    priors["truth-free: forced shots only, no repeat"] = h[0][0]
    priors["truth-free: forced shots, then repeated until settled"] = h[-1][0]
    print(f"EM from forced {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    h2 = em_model(day, G, iters=10, init="flat", on_iter=tracker("truth-free, model, from the league mix"))
    priors["truth-free: league mix, then repeated until settled"] = h2[-1][0]
    print(f"EM flat {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    h3 = em_table(day, G, iters=30, on_iter=tracker("truth-free, location mix"))
    priors["truth-free cheapest: range mix by location and value"] = h3[-1][0]
    print(f"EM table {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(iters).to_csv(OUT / "stage1_em_iterations.csv", index=False)

    t0 = time.time()
    for name, P in priors.items():
        sols[f"{name}: prior alone"] = P
        sols[f"{name}: placed per quarter"] = G.place(P)[0]
    main_free = "truth-free: forced shots, then repeated until settled"
    main_true = "trained on the 2014-15 log, other dates"
    sols[f"PLACEBO {main_free}: counts moved to another quarter"] = Gs.place(priors[main_free])[0]
    sols[f"PLACEBO {main_true}: counts moved to another quarter"] = Gs.place(priors[main_true])[0]
    print(f"placements {time.time() - t0:.1f}s", flush=True)

    sb = sols[f"{main_true}: placed per quarter"].argmax(1)
    C = noise_tables(day, forced, sb, truth, lg)
    raw = {k: per_shot(four(v), truth, lg) for k, v in sols.items()}
    cor = {k: per_shot(corrected(v, day, C), truth, lg) for k, v in sols.items()}
    ref = f"{main_true}: placed per quarter"
    bt = table(raw, ref, games[lg]).assign(scoring="raw")
    ct = table(cor, ref, games[lg]).assign(scoring="noise-corrected")
    band_tab = pd.concat([bt, ct], ignore_index=True)
    band_tab.to_csv(OUT / "stage1_range.csv", index=False)
    show = ["method", "scoring", "shots", "top1", "top1_minus_ref", "top1_minus_ref_se", "chance", "chance_minus_ref",
            "chance_minus_ref_se", "ll", "ll_minus_ref", "ll_minus_ref_se"]
    print(band_tab[show].round(4).to_string(index=False), flush=True)
    print(f"forced outright: {forced[lg].mean():.4f} of logged shots; served range = log range on the forced "
          f"{(sb[forced & lg] == truth[forced & lg]).mean():.4f}")

    # subsets: shooters of the old log, new shooters; forced or not; by location
    sub_rows = []
    keys = [ref, f"{main_free}: placed per quarter", f"truth-free cheapest: range mix by location and value: placed "
            f"per quarter", f"{main_true}: prior alone"]
    shooter_old = day.shooter.isin(old_shooters).to_numpy()
    masks = {"in the old 281-shooter log": lg & in_old, "logged, not in the old log": lg & ~in_old,
             "shooters the old log lacked": lg & ~shooter_old, "forced outright": lg & forced,
             "not forced": lg & ~forced}
    for sp in ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]:
        masks[f"spot: {sp}"] = lg & (day.spot == sp).to_numpy()
    for nm, m in masks.items():
        for k in keys:
            Qc = corrected(sols[k], day, C)
            r = per_shot(Qc, truth, m)
            sub_rows.append(dict(subset=nm, method=k, shots=int(m.sum()), top1=r["top1"].mean(),
                                 top1_se=clustered_se(r["top1"] - r["top1"].mean(), games[m]),
                                 chance=r["chance"].mean(), ll=r["ll"].mean()))
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(OUT / "stage1_range_subsets.csv", index=False)
    print(sub.pivot_table(index="subset", columns="method", values="top1", sort=False).round(3).to_string())
    print(sub.groupby("subset", sort=False).shots.first().to_string())

    # ---------------------------------------------------------------- skew of the forced shots
    sk = []
    tm = lambda m: np.bincount(truth[m], minlength=4) / max(m.sum(), 1)  # noqa: E731
    for v in (2, 3):
        mv = lg & (day.value == v).to_numpy()
        sk.append(dict(what=f"true mix, all logged {v}s", n=int(mv.sum()), **dict(zip(BANDS, tm(mv)))))
        sk.append(dict(what=f"true mix, forced logged {v}s", n=int((mv & forced).sum()),
                       **dict(zip(BANDS, tm(mv & forced)))))
        for gsz in (1, 2, 3):
            m = mv & forced & (gsize == gsz) if gsz < 3 else mv & forced & (gsize >= 3)
            sk.append(dict(what=f"true mix, forced {v}s in groups of {gsz}{'+' if gsz == 3 else ''}",
                           n=int(m.sum()), **dict(zip(BANDS, tm(m)))))
        for nm in ["truth-free: forced shots only, no repeat", main_free, main_true,
                   "truth-free cheapest: range mix by location and value"]:
            P4 = four(priors[nm])
            sk.append(dict(what=f"mean prior chances, all logged {v}s: {nm}", n=int(mv.sum()),
                           **dict(zip(BANDS, P4[mv].mean(0)))))
    sh_att = day.groupby("shooter").size()
    sk.append(dict(what="forced shots: shooter's attempts on the 10 dates, median (all logged: b0_2 column)",
                   n=int((forced & lg).sum()), b0_2=float(sh_att.reindex(day.shooter[lg]).median()),
                   b2_4=float(sh_att.reindex(day.shooter[forced & lg]).median())))
    skew = pd.DataFrame(sk)
    skew.to_csv(OUT / "stage1_forced_skew.csv", index=False)
    print(skew.round(4).to_string(index=False), flush=True)

    # ---------------------------------------------------------------- defender
    t0 = time.time()
    bst15 = dfn.fit_prior(train15, 2015)
    bst14 = dfn.fit_prior(s14, 2014)
    mem15 = dfn.membership(dfn.fit_membership(train15), day)
    mem14 = dfn.membership(dfn.fit_membership(s14), day)
    print(f"defender priors and membership {time.time() - t0:.0f}s (rounds {bst15.best_iteration}, "
          f"{bst14.best_iteration})", flush=True)
    on = dfn.trainable(day)
    slot = np.argmax(day[dfn.D].to_numpy() == day.def_id.to_numpy()[:, None], axis=1)
    des = shift_quarters(de)
    dsol = {}
    t0 = time.time()
    for label, bst, mem, season in [("prior trained on 2014-15's other dates", bst15, mem15, 2015),
                                    ("prior trained on 2013-14 only", bst14, mem14, 2015)]:
        X0 = dfn.prior(bst, day, season)
        dsol[f"{label}: prior alone"] = X0
        X = dfn.five(dfn.fit_counts(day, X0, mem, de))
        dsol[f"{label}: fitted per quarter"] = X
        dsol[f"{label}: PLACEBO counts moved to another quarter"] = dfn.five(dfn.fit_counts(day, X0, mem, des))
        # tempered: the prior mixed back at a share chosen on the OTHER dates (uses their truth: a scoring device)
        grid = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
        XT = np.zeros_like(X)
        chosen = []
        for d in DATES:
            here = (day.date == d).to_numpy()
            oth = on & ~here
            lls = [-np.mean(np.log(np.clip(((1 - e) * X + e * X0)[oth, slot[oth]], 1e-6, 1))) for e in grid]
            e = grid[int(np.argmin(lls))]
            chosen.append(e)
            XT[here] = (1 - e) * X[here] + e * X0[here]
        print(f"  {label}: prior share chosen on the other dates {sorted(set(chosen))}")
        dsol[f"{label}: fitted per quarter, tempered"] = XT
    print(f"defender fits {time.time() - t0:.1f}s", flush=True)
    dres = {k: dict(top1=(v[on].argmax(1) == slot[on]).astype(float),
                    chance=np.clip(v[on, slot[on]], 1e-6, 1), ll=-np.log(np.clip(v[on, slot[on]], 1e-6, 1)))
            for k, v in dsol.items()}
    dref = "prior trained on 2014-15's other dates: fitted per quarter"
    dtab = table(dres, dref, games[on])
    dtab.to_csv(OUT / "stage1_defender.csv", index=False)
    print(dtab[["method", "shots", "top1", "top1_minus_ref", "top1_minus_ref_se", "chance", "ll", "ll_minus_ref",
                "ll_minus_ref_se"]].round(4).to_string(index=False), flush=True)
    by = []
    for sp in ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]:
        m = on & (day.spot == sp).to_numpy()
        for k in [f"prior trained on 2013-14 only: {x}" for x in ("prior alone", "fitted per quarter",
                                                                   "fitted per quarter, tempered")] + [dref]:
            v = dsol[k]
            by.append(dict(spot=sp, method=k, shots=int(m.sum()), top1=(v[m].argmax(1) == slot[m]).mean(),
                           chance=v[m, slot[m]].mean()))
    by = pd.DataFrame(by)
    by.to_csv(OUT / "stage1_defender_by_spot.csv", index=False)
    print(by.pivot_table(index="spot", columns="method", values="top1", sort=False).round(3).to_string(), flush=True)

    # ---------------------------------------------------------------- make model
    t0 = time.time()
    off_all = base_logit(train15, day)
    print(f"base make model {time.time() - t0:.0f}s", flush=True)
    Pc = chances_inputs(priors[main_free], day)
    oh = np.zeros((len(day), 4))
    oh[np.arange(len(day))[lg], truth[lg]] = 1
    sets = {"play-by-play only (with the truth-free prior's range chances)": Pc,
            "+ the 2014-15-trained prior's chances (no new information, a control)":
                np.column_stack([Pc, chances_inputs(priors[main_true], day)]),
            "+ recovered range chances, truth-free prior": np.column_stack([Pc, chances_inputs(
                sols[f"{main_free}: placed per quarter"], day)]),
            "+ recovered range chances, cheapest truth-free prior": np.column_stack([Pc, chances_inputs(
                sols["truth-free cheapest: range mix by location and value: placed per quarter"], day)]),
            "+ recovered range chances, prior trained on the 2014-15 log": np.column_stack([Pc, chances_inputs(
                sols[f"{main_true}: placed per quarter"], day)]),
            "+ recovered range chances, prior trained on the 2013-14 log": np.column_stack([Pc, chances_inputs(
                sols["trained on the 2013-14 log: placed per quarter"], day)]),
            "PLACEBO + truth-free, counts moved to another quarter": np.column_stack([Pc, chances_inputs(
                sols[f"PLACEBO {main_free}: counts moved to another quarter"], day)]),
            "true range": np.column_stack([Pc, inter(oh[:, :3], day)]),
            "true distance": np.column_stack([Pc, distance_inputs(day.def_dist.fillna(0), day)])}
    mk, _ = layer(day[lg].reset_index(drop=True), off_all[lg], {k: v[lg] for k, v in sets.items()})
    mk.to_csv(OUT / "stage1_make_logged.csv", index=False)
    print(mk.round(5).to_string(index=False), flush=True)
    free = {k: v for k, v in sets.items() if not k.startswith(("true", "+ recovered range chances, prior trained"))}
    mk2, _ = layer(day, off_all, free)
    mk2.to_csv(OUT / "stage1_make_all.csv", index=False)
    print("every attempt, truth-free sets only:")
    print(mk2.round(5).to_string(index=False))
    # robustness: the base make model on the pinning agent's inputs (exact shot distance, x and y inside 10 ft, the
    # shot row's own clock), which carry some of the result (traps 1 and 2)
    for t in (train15, day):
        t["ax"] = t.x.abs()
    exact_f = ["spot_i", "ctx_i", "shot_dist", "ax", "y", "three", "period", "clock_s"]
    off_x = base_logit(train15, day, feats=exact_f)
    keep = ["play-by-play only (with the truth-free prior's range chances)",
            "+ recovered range chances, truth-free prior", "+ recovered range chances, prior trained on the 2014-15 log",
            "PLACEBO + truth-free, counts moved to another quarter", "true range", "true distance"]
    mk3, _ = layer(day[lg].reset_index(drop=True), off_x[lg], {k: sets[k][lg] for k in keep})
    mk3.to_csv(OUT / "stage1_make_logged_exact_inputs.csv", index=False)
    print("logged attempts, base make model on the exact (result-tainted) inputs:")
    print(mk3.round(5).to_string(index=False))
    # the served range mix against the log's, by shot value (the counts are one processing, the log another)
    mix = []
    for v in (2, 3):
        c = sv[sv.value == v][BANDS].sum()
        mix.append(dict(value=v, source="served counts, 10 dates", **(c / c.sum()).to_dict()))
        m = lg & (day.value == v).to_numpy()
        mix.append(dict(value=v, source="the log, 10 dates", **dict(zip(BANDS, np.bincount(truth[m], minlength=4)
                                                                         / m.sum()))))
    mix = pd.DataFrame(mix)
    mix.to_csv(OUT / "stage1_served_vs_log_mix.csv", index=False)
    print(mix.round(4).to_string(index=False))
    print(f"make tests {time.time() - t0:.0f}s; total {time.time() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
