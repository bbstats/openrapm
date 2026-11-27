"""The per-quarter solve for a whole regular season, restartable, truth-free by default.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/season_run.py <season> [step ...]

season 2015 = 2014-15, 2026 = 2025-26.  Steps, in order (default: all of them):
    counts    every complete date's served counts parsed once into cache/counts_<season>/ (a date is complete when
              its 36 quarter answers exist, and on a date with an overtime game the 9 whole-game answers too)
    ranges    the truth-free range prior (forced shots, then repeated until settled), cross-fitted by game; each
              shot's range chances given its quarter's counts; the same with each quarter's counts moved to the
              next quarter (placebo).  Each repeat is saved, so a stop resumes at the last one.
              2015 also: the prior trained on 2013-14's log, and the prior trained on 2014-15's own log
              (cross-fitted by game), each placed.
    defender  the closest-defender prior trained on 2013-14's log (heights, weights, positions, location, box-score
              rates), fitted per quarter to the served defender counts, date by date (saved per date); placebo
              with the counts moved to the next quarter.
    make      the make-model test: base make model cross-fitted by game on the season's own makes and play-by-play;
              the layer with and without the recovered range chances; placebo.  2015 also the true range and the
              true distance on the logged attempts.
    score     2015 only: the range and the defender against the complete log, overall, by location and by month.
writes out/<season>_*.csv and cache/<season>_*.parquet; progress to stdout (run it with output to a log file)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import BANDS, CACHE, K, Groups, clustered_se, date_complete, date_counts, shots  # noqa: E402
from bands import em_model, fit_truth, game_folds  # noqa: E402
import defender as dfn  # noqa: E402
from make import base_logit, chances_inputs, distance_inputs, inter, layer  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
STEPS = ["counts", "ranges", "defender", "make", "score"]


def say(msg):
    print(f"{time.strftime('%I:%M:%S %p')}  {msg}", flush=True)


def shift_quarters(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    q = t.qkey.str.rsplit("|", n=1)
    num = q.str[1].str.extract(r"q(\d)")[0]
    moved = num.notna()
    t.loc[moved, "qkey"] = q.str[0][moved] + "|q" + (num[moved].astype(int) % 4 + 1).astype(str)
    return t


def season_set(season: int, refresh: bool = False):
    """The season's attempts on complete dates, and their served counts.  The date list is frozen in
    cache/<season>_dates.txt by the counts step, so the later steps see the same dates while the pull goes on."""
    s = shots(season)
    ot = s.groupby("date").period.max() > 4
    manifest = CACHE / f"{season}_dates.txt"
    if refresh or not manifest.exists():
        dates = [d for d in sorted(s.date.dropna().unique()) if date_complete(season, d, bool(ot.get(d, False)))]
        manifest.write_text("\n".join(dates), encoding="utf-8")
    dates = manifest.read_text(encoding="utf-8").split()
    missing = sorted(set(s.date.dropna().unique()) - set(dates))
    sv, de = [], []
    for d in dates:
        a, b = date_counts(season, d, bool(ot.get(d, False)))
        sv.append(a)
        de.append(b)
    day = s[s.date.isin(dates)].reset_index(drop=True)
    return day, pd.concat(sv, ignore_index=True), pd.concat(de, ignore_index=True), dates, missing


def save_mat(path: Path, M: np.ndarray, prefix: str):
    pd.DataFrame(M, columns=[f"{prefix}{i}" for i in range(M.shape[1])]).to_parquet(path, index=False)


def load_mat(path: Path) -> np.ndarray:
    return pd.read_parquet(path).to_numpy()


def step_counts(season):
    t0 = time.time()
    day, sv, de, dates, missing = season_set(season, refresh=True)
    say(f"counts:{len(dates)} complete dates, {len(missing)} not complete {missing[:5]}{'...' if len(missing) > 5 else ''}; "
        f"{len(day)} attempts; shooter rows {len(sv)}, defender rows {len(de)} [{time.time() - t0:.0f}s]")
    tot = de.groupby("qkey")["overall"].sum()
    att = day.groupby("qkey").size()
    r = (tot / att.reindex(tot.index)).describe()
    say(f"defender Overall counts over the play-by-play's attempts per quarter key: {r.round(4).to_dict()}")


def step_ranges(season):
    day, sv, de, dates, _ = season_set(season)
    tag = f"{season}_{len(dates)}d"
    G = Groups(day, sv)
    say(f"ranges: {len(day)} attempts; exact {G.n_exact}, soft {G.n_soft}, without counts {G.n_none}, served beyond "
        f"the play-by-play {G.extra_served}; no-range share of exact counts "
        f"{sum(c[4] for _, c, e in G.items if e) / max(G.n_exact, 1):.4f}")
    # resume: the last saved repeat
    saved = sorted(CACHE.glob(f"{tag}_em_P_iter*.parquet"), key=lambda p: int(p.stem.rsplit("iter", 1)[1]))
    start, first = None, 0
    if saved:
        start = load_mat(saved[-1])
        first = int(saved[-1].stem.rsplit("iter", 1)[1])
        say(f"resuming from repeat {first}")
    done = CACHE / f"{tag}_em_Q.parquet"
    if not done.exists():
        def on_iter(it, P, Q, ll, secs):
            k = first + it
            save_mat(CACHE / f"{tag}_em_P_iter{k}.parquet", P, "p")
            say(f"  repeat {k}: count log likelihood {ll:.1f} [{secs:.0f}s placing]")
        h = em_model(day, G, iters=max(10 - first, 0), init="forced", on_iter=on_iter, start=start)
        P, Q, _ = h[-1]
        save_mat(CACHE / f"{tag}_em_P.parquet", P, "p")
        save_mat(done, Q, "q")
    P = load_mat(CACHE / f"{tag}_em_P.parquet")
    pl = CACHE / f"{tag}_em_Q_placebo.parquet"
    if not pl.exists():
        save_mat(pl, Groups(day, shift_quarters(sv)).place(P)[0], "q")
        say("placebo placed")
    if season == 2015:
        for name, make_prior in [("log2014", lambda: fit_truth(shots(2014))(day)), ("ownlog", lambda: own_log(day))]:
            path = CACHE / f"{tag}_{name}_Q.parquet"
            if path.exists():
                continue
            Pt = make_prior()
            save_mat(CACHE / f"{tag}_{name}_P.parquet", Pt, "p")
            save_mat(path, G.place(Pt)[0], "q")
            say(f"{name} prior placed")


def own_log(day):
    """The range prior trained on the season's own log, cross-fitted by game in 2 folds."""
    fold = game_folds(day, 2, seed=3)
    P = np.zeros((len(day), K))
    for k in range(2):
        P[fold == k] = fit_truth(day[fold != k])(day[fold == k])
    return P


def step_defender(season):
    day, sv, de, dates, _ = season_set(season)
    tag = f"{season}_{len(dates)}d"
    ddir = CACHE / f"{tag}_defender"
    ddir.mkdir(exist_ok=True)
    s14 = shots(2014)
    model_path = CACHE / "defender_prior_2014.txt"
    import lightgbm as lgb
    if model_path.exists():
        bst = lgb.Booster(model_file=str(model_path))
        bst.best_iteration = 0
    else:
        bst = dfn.fit_prior(s14, 2014)
        bst.save_model(str(model_path), num_iteration=bst.best_iteration)
    mem_models = dfn.fit_membership(s14)
    des = shift_quarters(de)
    t0 = time.time()
    for i, d in enumerate(dates):
        path = ddir / f"{d}.parquet"
        if path.exists():
            continue
        m = (day.date == d).to_numpy()
        sd = day[m].reset_index(drop=True)
        X0 = dfn.prior(bst, sd, season)
        mem = dfn.membership(mem_models, sd)
        X = dfn.fit_counts(sd, X0, mem, de[de.qkey.str.startswith(d)])
        Xp = dfn.fit_counts(sd, X0, mem, des[des.qkey.str.startswith(d)])
        out = sd[["game_id", "action_number"]].copy()
        for j in range(5):
            out[f"prior{j}"] = X0[:, j]
        for j in range(6):
            out[f"fit{j}"] = X[:, j]
            out[f"placebo{j}"] = Xp[:, j]
        out.to_parquet(path, index=False)
        if (i + 1) % 20 == 0:
            say(f"  defender: {i + 1} of {len(dates)} dates [{time.time() - t0:.0f}s]")
    say("defender done")


def step_make(season):
    day, sv, de, dates, _ = season_set(season)
    tag = f"{season}_{len(dates)}d"
    t0 = time.time()
    off = base_logit(None, day)
    say(f"base make model cross-fitted [{time.time() - t0:.0f}s]")
    P = load_mat(CACHE / f"{tag}_em_P.parquet")
    # four ranges only, "no range" dropped: a shortfall of counts against attempts follows the makes (placebo2.py)
    Pc = chances_inputs(P, day, no_range=False)
    Qf = load_mat(CACHE / f"{tag}_em_Q.parquet")
    sets = {"play-by-play only (with the truth-free prior's range chances)": Pc,
            "+ recovered range chances, truth-free prior": np.column_stack(
                [Pc, chances_inputs(Qf, day, no_range=False)]),
            "PLACEBO + truth-free, counts moved to another quarter": np.column_stack(
                [Pc, chances_inputs(load_mat(CACHE / f"{tag}_em_Q_placebo.parquet"), day, no_range=False)])}
    if Qf[:, 4].mean() > 0.002:          # 2024-25 on: the served "no range" as a sixth input, reported apart
        sets["+ recovered range chances, truth-free prior, with the no-range chance"] = np.column_stack(
            [Pc, chances_inputs(Qf, day, no_range=True)])
    mk, _ = layer(day, off, sets)
    mk.to_csv(OUT / f"{tag}_make_all.csv", index=False)
    say("every attempt:\n" + mk.round(5).to_string(index=False))
    by = []
    for sp in ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]:
        m = (day.spot == sp).to_numpy()
        t, _ = layer(day[m].reset_index(drop=True), off[m], {k: v[m] for k, v in sets.items()})
        by.append(t.assign(spot=sp))
    by = pd.concat(by, ignore_index=True)
    by.to_csv(OUT / f"{tag}_make_by_spot.csv", index=False)
    say("by location:\n" + by.pivot_table(index="spot", columns="inputs", values="gain", sort=False).round(5)
        .to_string())
    if season == 2015:
        lg = day.in_log.to_numpy()
        truth = day.band.to_numpy()
        oh = np.zeros((len(day), 4))
        oh[np.arange(len(day))[lg], truth[lg]] = 1
        sets2 = dict(sets)
        for name, lab in [("log2014", "prior trained on the 2013-14 log"), ("ownlog", "prior trained on the 2014-15 "
                                                                                     "log, other games")]:
            sets2[f"+ recovered range chances, {lab}"] = np.column_stack(
                [Pc, chances_inputs(load_mat(CACHE / f"{tag}_{name}_Q.parquet"), day, no_range=False)])
        sets2["true range"] = np.column_stack([Pc, inter(oh[:, :3], day)])
        sets2["true distance"] = np.column_stack([Pc, distance_inputs(day.def_dist.fillna(0), day)])
        dl = day[lg].reset_index(drop=True)
        mk2, per = layer(dl, off[lg], {k: v[lg] for k, v in sets2.items()})
        mk2.to_csv(OUT / f"{tag}_make_logged.csv", index=False)
        say("logged attempts:\n" + mk2.round(5).to_string(index=False))
        preds = dl[["game_id", "action_number", "shooter", "value", "made", "spot", "date"]].copy()
        preds["base_logit"] = off[lg]
        for k, v in per.items():
            if k.startswith("pred::"):
                preds[k[6:]] = v
        preds.to_parquet(CACHE / f"{tag}_make_preds_logged.parquet", index=False)
        parts = []
        for nm, m in period_masks(dl).items():
            t, _ = layer(dl[m].reset_index(drop=True), off[lg][m], {k: v[lg][m] for k, v in sets2.items()})
            parts.append(t.assign(subset=nm))
        for sp in ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]:
            m = (dl.spot == sp).to_numpy()
            t, _ = layer(dl[m].reset_index(drop=True), off[lg][m], {k: v[lg][m] for k, v in sets2.items()})
            parts.append(t.assign(subset=sp))
        parts = pd.concat(parts, ignore_index=True)
        parts.to_csv(OUT / f"{tag}_make_logged_subsets.csv", index=False)
        say("logged attempts, gain by subset:\n" + parts.pivot_table(index="subset", columns="inputs", values="gain",
                                                                    sort=False).round(5).to_string())


def step_score(season):
    if season != 2015:
        say("score: no per-shot truth for this season")
        return
    day, sv, de, dates, _ = season_set(season)
    tag = f"{season}_{len(dates)}d"
    lg = day.in_log.to_numpy()
    truth = day.band.to_numpy()
    games = day.game_id.to_numpy()
    G = Groups(day, sv)
    forced = G.forced()
    has_counts = np.ones(len(day), bool)
    for idx, c, exact in G.items:
        if c is None:
            has_counts[idx] = False
    say(f"score: {(~has_counts).sum()} attempts in quarters with no served counts are left out of every score")
    lg = lg & has_counts
    Qown = load_mat(CACHE / f"{tag}_ownlog_Q.parquet")
    sb = Qown.argmax(1)
    month = day.date.str[:7].to_numpy()
    # noise correction: the served-to-log table from the forced shots of other months
    C = {}
    for mo in np.unique(month):
        for v in (2, 3):
            src = forced & lg & (month != mo) & (day.value == v).to_numpy()
            M = np.ones((K, 4))
            np.add.at(M, (sb[src], truth[src]), 1)
            C[(mo, v)] = M / M.sum(1, keepdims=True)

    def corr(Q):
        out = np.zeros((len(Q), 4))
        for (mo, v), M in C.items():
            m = (month == mo) & (day.value == v).to_numpy()
            out[m] = Q[m] @ M
        return out
    sols = {"truth-free prior alone": load_mat(CACHE / f"{tag}_em_P.parquet"),
            "truth-free, placed per quarter": load_mat(CACHE / f"{tag}_em_Q.parquet"),
            "prior from the 2013-14 log, placed per quarter": load_mat(CACHE / f"{tag}_log2014_Q.parquet"),
            "prior from the 2014-15 log, other games, placed per quarter": Qown,
            "PLACEBO truth-free, counts moved to another quarter": load_mat(CACHE / f"{tag}_em_Q_placebo.parquet")}
    rows = []
    say(f"forced outright: {forced[lg].mean():.4f} of logged attempts; served range = log range on them "
        f"{(sb[forced & lg] == truth[forced & lg]).mean():.4f}")
    subsets = {"all": lg}
    for sp in ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]:
        subsets[sp] = lg & (day.spot == sp).to_numpy()
    for nm, m in period_masks(day).items():
        subsets[nm] = lg & m
    subsets["forced outright"] = lg & forced
    subsets["not forced"] = lg & ~forced
    for mo in np.unique(month):
        subsets[f"month {mo}"] = lg & (month == mo)
    for name, Q in sols.items():
        Qc = corr(Q)
        for sname, m in subsets.items():
            pt = np.clip(Qc[m, truth[m]], 1e-6, 1)
            top = (Qc[m].argmax(1) == truth[m]).astype(float)
            rows.append(dict(method=name, subset=sname, shots=int(m.sum()), top1=top.mean(),
                             top1_se=clustered_se(top - top.mean(), games[m]), chance=pt.mean(),
                             log_loss=-np.log(pt).mean()))
    rt = pd.DataFrame(rows)
    rt.to_csv(OUT / f"{tag}_range_scores.csv", index=False)
    say("range right, noise-corrected:\n" + rt.pivot_table(index="subset", columns="method", values="top1",
                                                         sort=False).round(3).to_string())
    # defender
    ddir = CACHE / f"{tag}_defender"
    X = pd.concat([pd.read_parquet(ddir / f"{d}.parquet") for d in dates], ignore_index=True)
    X = day[["game_id", "action_number"]].merge(X, on=["game_id", "action_number"], how="left")
    on = dfn.trainable(day) & has_counts
    slot = np.argmax(day[dfn.D].to_numpy() == day.def_id.to_numpy()[:, None], axis=1)
    rows = []
    for name, cols in [("prior from 2013-14 alone", [f"prior{j}" for j in range(5)]),
                       ("fitted per quarter", [f"fit{j}" for j in range(5)]),
                       ("PLACEBO counts moved to another quarter", [f"placebo{j}" for j in range(5)])]:
        V = X[cols].to_numpy()
        V = V / V.sum(1, keepdims=True)
        for sname, m in [("all", on)] + [(sp, on & (day.spot == sp).to_numpy()) for sp in
                                         ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]] + \
                [(nm, on & mm) for nm, mm in period_masks(day).items()]:
            pt = np.clip(V[m, slot[m]], 1e-6, 1)
            top = (V[m].argmax(1) == slot[m]).astype(float)
            rows.append(dict(method=name, subset=sname, shots=int(m.sum()), top1=top.mean(),
                             top1_se=clustered_se(top - top.mean(), games[m]), chance=pt.mean(),
                             log_loss=-np.log(pt).mean()))
    dt = pd.DataFrame(rows)
    dt.to_csv(OUT / f"{tag}_defender_scores.csv", index=False)
    say("defender right:\n" + dt.pivot_table(index="subset", columns="method", values="top1", sort=False).round(3)
        .to_string())
    # one row per shot for the lead
    per = day[["game_id", "action_number", "date", "shooter", "value", "made", "spot"] + dfn.D].copy()
    for nm, Q in [("free", sols["truth-free, placed per quarter"]), ("log", Qown),
                  ("free_prior", sols["truth-free prior alone"])]:
        for j, b in enumerate(BANDS + ["none"]):
            per[f"{nm}_{b}"] = Q[:, j]
    for j in range(5):
        per[f"def_p{j + 1}"] = X[f"fit{j}"].to_numpy() / X[[f"fit{k}" for k in range(5)]].sum(1).to_numpy()
    per["def_p_none"] = X["fit5"].to_numpy()
    per["forced"] = forced
    per["has_counts"] = has_counts
    path = OUT / f"{tag}_per_shot.parquet"
    per.to_parquet(path, index=False)
    say(f"per-shot file {path}: {len(per)} rows")


def period_masks(day):
    month = pd.to_datetime(day.date)
    ot_games = set(day.loc[day.period > 4, "game_id"])
    ot = day.game_id.isin(ot_games).to_numpy()
    return {"October to December": (month.dt.month >= 10).to_numpy(),
            "January to April": (month.dt.month <= 4).to_numpy(),
            "games with overtime": ot, "games without overtime": ~ot}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    season = int(sys.argv[1])
    steps = sys.argv[2:] or STEPS
    T0 = time.time()
    for st in steps:
        t0 = time.time()
        say(f"--- {st} ---")
        globals()[f"step_{st}"](season)
        say(f"--- {st} done in {time.time() - t0:.0f}s ---")
    say(f"all done in {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
