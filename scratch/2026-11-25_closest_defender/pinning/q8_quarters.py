"""Follow-up: per-game against per-quarter counts on the same 10 dates (every fourth of the 38).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q8_quarters.py

The same puzzle is solved on the same shots twice: with each game's counts and with each quarter's counts (overtime
gets the game's counts less the four quarters').  A is attempts only, known before the result; B adds the makes,
known after the result, and stays a separate row.  Band chances are noise-corrected with a served-against-log table
fitted on the forced shots of the OTHER dates; defender chances are mixed back with their prior at a share chosen on
the OTHER dates.  Two defender priors: this folder's simple one (fitted on games outside the 38 dates) and the
shotlog agent's box_bio chances (held out by game in 5 folds; used only on logged shots, the simple prior elsewhere).
Placebos: counts shuffled across games; counts moved to another quarter of the same game.  Ceiling: the log's own
per-quarter counts.  Then, on 4 dates, each shooter's quarter split into shots under 10 ft and 10 ft and out.

writes q8_checks.csv, q8_band.csv, q8_defender.csv, q8_distance.csv, q8_make.csv, q8_inside.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (BANDS, PBP_FEATURES, exact_marginals, lgb_params, load_shots, served_dates,  # noqa: E402
                    soft_marginals, split)
from pull import INSIDE_DATES, QUARTER_DATES  # noqa: E402
from q2_bands import fit_band_model, served_counts  # noqa: E402
from q3_defender import CATS, D, fit_membership, fit_prior, prior_probs, run_ipf, served_dict  # noqa: E402

COLS = [f"{k}_{b}" for k in ["FG2A", "FG2M", "FG3A", "FG3M"] for b in BANDS]
RNG = np.random.default_rng(11)


# ---------------------------------------------------------------- counts
def quarter_shooter_counts(day, dates, prefix=""):
    """(qkey, player) -> the 16 counts, from the served per-quarter answers; overtime = game less quarters."""
    sh = pd.read_parquet(HERE / "served_shooter_2015.parquet")
    sh = sh[sh.date.isin(dates) & sh.kind.str.contains("_q")]
    if prefix:
        sh = sh[sh.kind.str.startswith(prefix)]
        sh = sh.assign(kind=sh.kind.str[len(prefix):])
    else:
        sh = sh[~sh.kind.str.startswith("in_")]
    sh = sh.assign(band=sh.kind.str.rsplit("_q", n=1).str[0], q=sh.kind.str.rsplit("_q", n=1).str[1])
    sh = sh[sh.band.isin(BANDS)]
    sh["qkey"] = sh.date.astype(str) + "|q" + sh.q.astype(str)
    w = sh.pivot_table(index=["qkey", "player"], columns="band", values=["FG2A", "FG2M", "FG3A", "FG3M"],
                       fill_value=0)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reindex(columns=COLS, fill_value=0)
    w.index.names = ["date", "player"]
    return w


def add_overtime(w_q, w_game, day):
    ot = []
    for (date, shooter) in day[day.period > 4][["date", "shooter"]].drop_duplicates().itertuples(index=False):
        if (date, shooter) not in w_game.index:
            continue
        r = w_game.loc[(date, shooter)].copy()
        for q in "1234":
            k = (f"{date}|q{q}", shooter)
            if k in w_q.index:
                r = r - w_q.loc[k]
        ot.append(pd.Series(r.clip(lower=0).values, index=r.index, name=(f"{date}|OT", shooter)))
    if not ot:
        return w_q
    o = pd.DataFrame(ot)
    o.index = pd.MultiIndex.from_tuples(o.index, names=["date", "player"])
    return pd.concat([w_q, o])


def quarter_defender_counts(dates):
    de = pd.read_parquet(HERE / "served_defender_2015.parquet")
    de = de[de.date.isin(dates) & de.cat.str.contains("_q")]
    out = {}
    for r in de.itertuples():
        cat, q = r.cat.rsplit("_q", 1)
        out.setdefault(f"{r.date}|q{q}", {})[(r.player, cat)] = (float(r.dfga), float(r.dfgm))
    for key, d in out.items():
        for p in {k[0] for k in d}:
            ov, th = d.get((p, "overall"), (0, 0)), d.get((p, "three"), (0, 0))
            d[(p, "two")] = (ov[0] - th[0], ov[1] - th[1])
        for k in [k for k in d if k[1] not in CATS]:
            del d[k]
    game = served_dict(dates)
    for date in dates:
        ot = {}
        for (p, c), (a, m) in game.get(date, {}).items():
            sa = sum(out.get(f"{date}|q{q}", {}).get((p, c), (0, 0))[0] for q in "1234")
            sm = sum(out.get(f"{date}|q{q}", {}).get((p, c), (0, 0))[1] for q in "1234")
            if a - sa > 0:
                ot[(p, c)] = (a - sa, max(m - sm, 0))
        out[f"{date}|OT"] = ot
    return out


def check_sums(day, w_game, w_q, dq, dg, dates):
    """The four quarters against the game, for shooter-games and defender-games without overtime (with overtime the
    quarters must be at most the game)."""
    ot_games = set(day[day.period > 4].game_id)
    sg = day.groupby(["date", "shooter"]).game_id.first()
    rows = []
    for date in dates:
        # shooters
        q = sum(w_q.reindex([(f"{date}|q{k}", p) for p in sg.loc[date].index]).fillna(0).values
                for k in "1234")
        g = w_game.reindex([(date, p) for p in sg.loc[date].index]).fillna(0).values
        no_ot = ~sg.loc[date].isin(ot_games).values
        rows.append(dict(date=date, side="shooter", player_games=int(no_ot.sum()),
                         quarters_equal_game=float((q[no_ot] == g[no_ot]).all(1).mean()),
                         ot_player_games=int((~no_ot).sum()),
                         ot_quarters_at_most_game=float((q[~no_ot] <= g[~no_ot]).all(1).mean()) if (~no_ot).any()
                         else np.nan))
        # defenders
        gd = dg.get(date, {})
        players = {k[0] for k in gd}
        dgame = day[day.date == date]
        pg = {}
        for c in D:
            for p, gid in zip(dgame[c], dgame.game_id):
                pg[p] = gid
        eq, n, ok_ot, n_ot = 0, 0, 0, 0
        for p in players:
            qs = np.array([[dq.get(f"{date}|q{k}", {}).get((p, c), (0, 0))[0] for c in CATS] for k in "1234"]).sum(0)
            gm = np.array([gd.get((p, c), (0, 0))[0] for c in CATS])
            if pg.get(p) in ot_games:
                n_ot += 1
                ok_ot += (qs <= gm).all()
            else:
                n += 1
                eq += (qs == gm).all()
        rows.append(dict(date=date, side="defender", player_games=n, quarters_equal_game=eq / max(n, 1),
                         ot_player_games=n_ot, ot_quarters_at_most_game=ok_ot / max(n_ot, 1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- placement
def place_keys(day, P, counts_of, keys):
    out = P.copy()
    for key, idx in day.groupby(keys).indices.items():
        c = counts_of(key)
        if c is None or c.sum() == 0:
            continue
        out[idx] = exact_marginals(P[idx], c) if c.sum() == len(idx) else soft_marginals(P[idx], c)
    return out


def counts_fn(w, mode):
    idx = set(w.index)

    def f(key):
        date, shooter, value = key[:3]
        if (date, shooter) not in idx:
            return None
        r = w.loc[(date, shooter)]
        k = "FG2" if value == 2 else "FG3"
        a = np.array([r[f"{k}A_{b}"] for b in BANDS], int)
        if mode == "A":
            return a
        m = np.array([r[f"{k}M_{b}"] for b in BANDS], int)
        return m if key[3] == 1 else a - m
    return f


def place(day, P, w, mode):
    keys = ["date", "shooter", "value"] + (["made"] if mode == "B" else [])
    return place_keys(day, P, counts_fn(w, mode), keys)


def forced(day, w, mode):
    keys = ["date", "shooter", "value"] + (["made"] if mode == "B" else [])
    f = np.zeros(len(day), bool)
    cf = counts_fn(w, mode)
    for key, idx in day.groupby(keys).indices.items():
        c = cf(key)
        if c is not None and c.sum() == len(idx) and (c > 0).sum() == 1:
            f[idx] = True
    return f


def noise_correct(day, Q, fmask, truth, lg):
    """Each shot's chances through a served-band-to-log-band table from the forced shots of the other dates."""
    out = np.zeros_like(Q)
    sb = Q.argmax(1)
    dd = day.gdate.to_numpy()
    for d in np.unique(dd):
        here = dd == d
        for v in (2, 3):
            src = fmask & lg & ~here & (day.value == v).to_numpy()
            C = np.ones((4, 4))
            np.add.at(C, (sb[src], truth[src]), 1)
            C /= C.sum(1, keepdims=True)
            m = here & (day.value == v).to_numpy()
            out[m] = Q[m] @ C
    return out


def log_counts(day):
    """(key, shooter) -> the counts the log itself gives, for groups whose every attempt is logged."""
    cov = day.groupby(["date", "shooter"]).in_log.agg(["sum", "size"])
    full = cov[cov["sum"] == cov["size"]].index
    d = day.set_index(["date", "shooter"])
    d = d[d.index.isin(full)].reset_index()
    d["k"] = np.where(d.value == 3, "FG3", "FG2")
    a = d.groupby(["date", "shooter", "k", "band"]).size()
    m = d.groupby(["date", "shooter", "k", "band"]).made.sum()
    rows = {}
    for (date, shooter, k, band), n in a.items():
        r = rows.setdefault((date, shooter), {c: 0 for c in COLS})
        r[f"{k}A_{BANDS[band]}"] = int(n)
        r[f"{k}M_{BANDS[band]}"] = int(m[(date, shooter, k, band)])
    w = pd.DataFrame.from_dict(rows, orient="index")
    w.index = pd.MultiIndex.from_tuples(w.index, names=["date", "player"])
    return w.reindex(columns=COLS, fill_value=0)


def shuffle_across_games(day, w):
    t = day.assign(n2=day.value == 2, n3=day.value == 3, m2=(day.value == 2) & (day.made == 1),
                   m3=(day.value == 3) & (day.made == 1))
    g = t.groupby(["date", "shooter"])[["n2", "n3", "m2", "m3"]].sum()
    g = g[g.index.isin(w.index)]
    out = w.copy()
    for _, grp in g.groupby(["n2", "n3", "m2", "m3"]):
        keys = list(grp.index)
        if len(keys) < 2:
            continue
        perm = RNG.permutation(len(keys))
        out.loc[keys] = w.loc[[keys[p] for p in perm]].values
    return out


def shift_quarters(w):
    """Each shooter's quarter counts moved one quarter on (q1 gets q4's, q2 gets q1's ...); overtime kept."""
    out = w.copy()
    for (key, p) in w.index:
        if "|q" not in key:
            continue
        date, q = key.split("|q")
        src = (f"{date}|q{(int(q) - 2) % 4 + 1}", p)
        out.loc[(key, p)] = w.loc[src].values if src in w.index else 0
    return out


def shuffle_def_games(dq):
    """Each defender's counts for a quarter number taken from another date's same quarter."""
    by_q = {}
    for key, d in dq.items():
        by_q.setdefault(key.split("|")[1], []).append(key)
    out = {k: {} for k in dq}
    for q, keys in by_q.items():
        players = {p for k in keys for (p, c) in dq[k]}
        for p in players:
            have = [k for k in keys if any(pp == p for (pp, c) in dq[k])]
            if len(have) < 2:
                continue
            tgt = list(np.roll(RNG.permutation(have), 1))
            for a, b in zip(have, tgt):
                for c in CATS:
                    if (p, c) in dq[b]:
                        out[a][(p, c)] = dq[b][(p, c)]
    return out


def shift_def_quarters(dq):
    out = {}
    for key, d in dq.items():
        if "|q" not in key:
            out[key] = d
            continue
        date, q = key.split("|q")
        out[key] = dq.get(f"{date}|q{(int(q) - 2) % 4 + 1}", {})
    return out


# ---------------------------------------------------------------- scoring
def per_shot(Q, truth, mask):
    pt = np.clip(Q[mask, truth[mask]], 1e-6, 1)
    return dict(top1=(Q[mask].argmax(1) == truth[mask]).astype(float), chance=pt, ll=-np.log(pt))


def clustered_se(x, games):
    g = pd.Series(x).groupby(np.asarray(games)).sum()
    return float(np.sqrt(len(g)) * g.std() / len(x))


def table(results, ref, games):
    """Mean of each metric, and the difference from `ref` with its standard error clustered by game."""
    rows = []
    for name, r in results.items():
        row = dict(method=name, shots=len(r["top1"]))
        for m in ("top1", "chance", "ll"):
            row[m] = r[m].mean()
            if name != ref:
                d = r[m] - results[ref][m]
                row[f"{m}_minus_{'game' if 'game' in ref else 'ref'}"] = d.mean()
                row[f"{m}_diff_se"] = clustered_se(d, games)
        rows.append(row)
    return pd.DataFrame(rows)


def make_table(t, off, sets):
    import statsmodels.api as sm
    from sklearn.model_selection import GroupKFold
    y = t.made.to_numpy()
    rows, base, per = [], None, {}
    for name, X in sets.items():
        pred = np.zeros(len(t))
        for tr, te in GroupKFold(n_splits=5).split(X, y, t.game_id):
            Xtr = sm.add_constant(np.column_stack([X[tr], off[tr]]), has_constant="add")
            Xte = sm.add_constant(np.column_stack([X[te], off[te]]), has_constant="add")
            m = sm.GLM(y[tr], Xtr, family=sm.families.Binomial()).fit_regularized(alpha=1e-4, L1_wt=0.0)
            pred[te] = m.predict(Xte)
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        lli = -(y * np.log(pred) + (1 - y) * np.log(1 - pred))
        if base is None:
            base = lli
        per[name] = lli
        rows.append(dict(inputs=name, log_loss=lli.mean(), gain=(base - lli).mean(),
                         gain_se_by_game=clustered_se(base - lli, t.game_id)))
    mk = pd.DataFrame(rows)
    if "A per game" in per:
        mk["gain_over_A_per_game"] = [(per["A per game"] - per[k]).mean() for k in mk.inputs]
        mk["gain_over_A_per_game_se"] = [clustered_se(per["A per game"] - per[k], t.game_id) for k in mk.inputs]
    tb = float(mk.loc[mk.inputs == "true band", "gain"].iloc[0])
    td = float(mk.loc[mk.inputs == "true distance", "gain"].iloc[0])
    mk["share_of_true_band_gain"] = mk.gain / tb
    mk["share_of_true_distance_gain"] = mk.gain / td
    return mk


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    import lightgbm as lgb
    sh = pd.read_parquet(HERE / "served_shooter_2015.parquet")
    de = pd.read_parquet(HERE / "served_defender_2015.parquet")
    bandq = sh.kind.str.rsplit("_q", n=1).str[0].isin(BANDS) & sh.kind.str.contains("_q")
    nq_s = sh[bandq].groupby("date").kind.nunique()
    nq_d = de[de.cat.str.contains("_q")].groupby("date").cat.nunique()
    dates = [d for d in QUARTER_DATES() if nq_s.get(d, 0) == 16 and nq_d.get(d, 0) >= 20]
    print(f"dates with every per-quarter answer: {len(dates)} of {len(QUARTER_DATES())}")
    s = load_shots()
    train, _ = split(s, served_dates())
    day = s[s.date.isin(dates)].reset_index(drop=True)
    day["gdate"] = day.date
    day["qkey"] = np.where(day.period <= 4, day.date + "|q" + day.period.astype(int).astype(str), day.date + "|OT")
    dq_ = day.assign(date=day.qkey)
    lg = day.in_log.to_numpy()
    truth = day.band.to_numpy()
    games = day.game_id.to_numpy()
    print(f"dates {len(dates)}, games {day.game_id.nunique()}, FGA {len(day)}, logged {lg.sum()}, "
          f"overtime games {day[day.period > 4].game_id.nunique()}; training shots {len(train)}")

    w_game = served_counts(dates)
    w_q = add_overtime(quarter_shooter_counts(day, dates), w_game, day)
    d_game = served_dict(dates)
    d_q = quarter_defender_counts(dates)
    chk = check_sums(day, w_game, w_q, d_q, d_game, dates)
    print(chk.round(4).to_string(index=False))
    chk.to_csv(HERE / "q8_checks.csv", index=False)

    # ------------------------------------------------ band
    P = fit_band_model(train, PBP_FEATURES).predict(day[PBP_FEATURES])
    sol = {}
    sol["play-by-play model alone"] = P
    for mode in ("A", "B"):
        sol[f"{mode} per game"] = place(day, P, w_game, mode)
        sol[f"{mode} per quarter"] = place(dq_, P, w_q, mode)
    fg, fq = forced(day, w_game, "A"), forced(dq_, w_q, "A")
    fgB, fqB = forced(day, w_game, "B"), forced(dq_, w_q, "B")
    sol["A per game, noise-corrected"] = noise_correct(day, sol["A per game"], fg, truth, lg)
    sol["A per quarter, noise-corrected"] = noise_correct(day, sol["A per quarter"], fq, truth, lg)
    sol["PLACEBO A per quarter, counts shuffled across games"] = place(dq_, P, shuffle_across_games(dq_, w_q), "A")
    sol["PLACEBO A per quarter, counts moved to another quarter"] = place(dq_, P, shift_quarters(w_q), "A")
    res = {k: per_shot(v, truth, lg) for k, v in sol.items()}
    bt = table(res, "A per game", games[lg])
    bt.loc[len(bt)] = dict(method="share of logged shots forced outright, A per game", top1=fg[lg].mean())
    bt.loc[len(bt)] = dict(method="share of logged shots forced outright, A per quarter", top1=fq[lg].mean())
    bt.loc[len(bt)] = dict(method="share forced outright, B per game (after the result)", top1=fgB[lg].mean())
    bt.loc[len(bt)] = dict(method="share forced outright, B per quarter (after the result)", top1=fqB[lg].mean())
    bt.loc[len(bt)] = dict(method="forced per quarter: served band = log band", shots=int((fq & lg).sum()),
                           top1=(sol["A per quarter"][fq & lg].argmax(1) == truth[fq & lg]).mean())
    # ceiling: the log's own counts, on shooter-games whose every attempt is logged
    cov = day.groupby(["date", "shooter"]).in_log.transform("all").to_numpy()
    full = cov & lg
    wl_g, wl_q = log_counts(day), log_counts(dq_)
    ceil = {"A per game, served counts": place(day, P, w_game, "A"),
            "A per game, the log's own counts": place(day, P, wl_g, "A"),
            "A per quarter, served counts": place(dq_, P, w_q, "A"),
            "A per quarter, the log's own counts": place(dq_, P, wl_q, "A"),
            "B per quarter, the log's own counts (after the result)": place(dq_, P, wl_q, "B")}
    ct = table({k: per_shot(v, truth, full) for k, v in ceil.items()}, "A per game, served counts", games[full])
    ct["method"] = "[shooter-games fully logged] " + ct.method
    bt = pd.concat([bt, ct], ignore_index=True)
    print(bt.round(4).to_string(index=False))
    bt.to_csv(HERE / "q8_band.csv", index=False)

    # ------------------------------------------------ distance and the make model
    sp_band = train.groupby(["spot", "band"]).def_dist.mean().unstack()
    t = day[lg].reset_index(drop=True)
    tl = np.where(lg)[0]
    dist = t.def_dist.to_numpy()
    means = sp_band.reindex(t.spot).to_numpy()
    rows = []
    for name in ["play-by-play model alone", "A per game", "A per quarter", "A per quarter, noise-corrected",
                 "B per game", "B per quarter"]:
        e = (sol[name][tl] * means).sum(1)
        rows.append(dict(method=name, r2_distance=1 - ((dist - e) ** 2).sum() / ((dist - dist.mean()) ** 2).sum()))
    tb = np.zeros((len(t), 4))
    tb[np.arange(len(t)), t.band] = 1
    e = (tb * means).sum(1)
    rows.append(dict(method="the true band (ceiling)", r2_distance=1 - ((dist - e) ** 2).sum() /
                     ((dist - dist.mean()) ** 2).sum()))
    dt = pd.DataFrame(rows)
    print(dt.round(4).to_string(index=False))
    dt.to_csv(HERE / "q8_distance.csv", index=False)

    base = lgb.train(lgb_params("binary"), lgb.Dataset(train[PBP_FEATURES], train.made,
                                                       categorical_feature=["spot_i", "ctx_i"]), 400)
    p0 = np.clip(base.predict(t[PBP_FEATURES]), 1e-4, 1 - 1e-4)
    off = np.log(p0 / (1 - p0))
    three, rim = t.three.to_numpy(), (t.spot == "rim").to_numpy().astype(float)

    def inter(X):
        return np.column_stack([X, X * three[:, None], X * rim[:, None]])
    PB = inter(P[tl][:, 1:])
    sets = {"play-by-play only, with its band chances": PB,
            "true distance": np.column_stack([PB, inter(np.column_stack([np.minimum(dist, 12), np.log1p(dist),
                                                                         np.minimum(dist, 2)]))]),
            "true band": np.column_stack([PB, inter(tb[:, 1:])])}
    for name in ["A per game", "A per quarter", "A per quarter, noise-corrected",
                 "PLACEBO A per quarter, counts shuffled across games",
                 "PLACEBO A per quarter, counts moved to another quarter", "B per quarter"]:
        label = ("AFTER THE RESULT: " + name) if name.startswith("B") else name
        sets[label] = np.column_stack([PB, inter(sol[name][tl][:, 1:])])
    mk = make_table(t, off, sets)
    print(mk.round(5).to_string(index=False))
    mk.to_csv(HERE / "q8_make.csv", index=False)

    # ------------------------------------------------ defender
    bio = pd.read_parquet(HERE / "bio.parquet").drop_duplicates("player").set_index("player")
    tr = train[train.valid & (train[D].to_numpy() == train.def_id.to_numpy()[:, None]).any(1)]
    X_simple = prior_probs(fit_prior(tr, bio), day, bio)
    X_shotlog, covered = shotlog_prior(day, X_simple)
    print(f"shotlog prior covers {covered.mean():.4f} of the dates' attempts, {covered[lg].mean():.4f} of logged ones")
    mem = fit_membership(tr)(day)
    cands = day[D].to_numpy()
    slot = np.argmax(cands == day.def_id.fillna(-1).to_numpy()[:, None], axis=1)
    on = (cands == day.def_id.fillna(-1).to_numpy()[:, None]).any(1) & lg & day.valid.to_numpy()
    dsol = {}
    for pname, X0 in [("simple prior", X_simple), ("shotlog prior", X_shotlog)]:
        dsol[f"{pname} alone"] = X0
        for mode in ("A", "B"):
            dsol[f"{pname}: {mode} per game"] = run_ipf(day, X0, mem, d_game, mode)
            dsol[f"{pname}: {mode} per quarter"] = run_ipf(dq_, X0, mem, d_q, mode)
        for lvl in ("game", "quarter"):
            dsol[f"{pname}: A per {lvl}, tempered"] = temper(dsol[f"{pname}: A per {lvl}"], X0, day, slot, on)
        dsol[f"{pname}: PLACEBO A per quarter, counts shuffled across games"] = \
            run_ipf(dq_, X0, mem, shuffle_def_games(d_q), "A")
        dsol[f"{pname}: PLACEBO A per quarter, counts moved to another quarter"] = \
            run_ipf(dq_, X0, mem, shift_def_quarters(d_q), "A")
    dres = {k: per_shot(v, slot, on) for k, v in dsol.items()}
    parts = []
    for pname in ("simple prior", "shotlog prior"):
        sub = {k: v for k, v in dres.items() if k.startswith(pname)}
        parts.append(table(sub, f"{pname}: A per game", games[on]))
    dtab = pd.concat(parts, ignore_index=True)
    print(dtab.round(4).to_string(index=False))
    dtab.to_csv(HERE / "q8_defender.csv", index=False)

    # ------------------------------------------------ inside and outside 10 ft, 4 dates
    ins = inside_split(day, dq_, P, w_q, truth, lg, games)
    if ins is not None:
        print(ins.round(4).to_string(index=False))
        ins.to_csv(HERE / "q8_inside.csv", index=False)


def temper(X, X0, day, slot, on, grid=(0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)):
    out = np.zeros_like(X)
    dd = day.gdate.to_numpy()
    chosen = []
    for d in np.unique(dd):
        here = dd == d
        other = on & ~here
        lls = [-np.mean(np.log(np.clip(((1 - e) * X + e * X0)[other, slot[other]], 1e-6, 1))) for e in grid]
        e = grid[int(np.argmin(lls))]
        chosen.append(e)
        out[here] = (1 - e) * X[here] + e * X0[here]
    print("  prior share chosen on the other dates:", sorted(set(chosen)))
    return out


def shotlog_prior(day, fallback):
    """The shotlog agent's held-out box_bio chances, matched to this table's shots by game, shooter, period, x, y,
    result and true distance; the simple prior where no match."""
    L = pd.read_parquet(HERE.parent / "shotlog" / "out" / "long.parquet",
                        columns=["shot", "cand", "game_id", "shooter", "period", "x", "y", "made", "def_dist"])
    C = pd.read_parquet(HERE.parent / "shotlog" / "out" / "proxy_chances.parquet", columns=["shot", "cand",
                                                                                            "p_box_bio"])
    assert (L.shot.to_numpy() == C.shot.to_numpy()).all() and (L.cand.to_numpy() == C.cand.to_numpy()).all()
    L["p"] = C.p_box_bio.to_numpy()
    keys = ["game_id", "shooter", "period", "x", "y", "made", "def_dist"]
    one = L.drop_duplicates("shot")[["shot"] + keys]
    for k in ["shooter", "period", "made"]:
        one[k] = one[k].astype("int64")
    one = one[~one.duplicated(keys, keep=False)]
    d = day[keys].copy().reset_index()
    for k in ["shooter", "period", "made"]:
        d[k] = d[k].astype("int64")
    m = d.merge(one, on=keys, how="left")
    out = fallback.copy()
    covered = np.zeros(len(day), bool)
    sc = L.cand.to_numpy().reshape(-1, 5)        # rows are five to a shot, shot = 0, 1, 2, ...
    sp = L.p.to_numpy().reshape(-1, 5)
    cands = day[D].to_numpy()
    hit = m.shot.notna().to_numpy()
    rows = m["index"].to_numpy()[hit]
    shots = m.shot.to_numpy()[hit].astype(int)
    for i, sh in zip(rows, shots):
        order = [np.where(sc[sh] == c)[0] for c in cands[i]]
        if any(len(o) != 1 for o in order):
            continue
        vals = sp[sh][[o[0] for o in order]]
        out[i] = vals / vals.sum()
        covered[i] = True
    return out, covered


def inside_split(day, dq_, P, w_q, truth, lg, games):
    dates = INSIDE_DATES()
    w_in = quarter_shooter_counts(day, dates, prefix="in_")
    if len(w_in) == 0:
        print("no inside-10-ft answers yet")
        return None
    on4 = day.date.isin(dates).to_numpy()
    d4 = dq_[on4].reset_index(drop=True)
    P4, t4, l4, g4 = P[on4], truth[on4], lg[on4], games[on4]
    d4["inside"] = ((d4.value == 2) & (d4.shot_dist < 10)).astype(int)
    idx_in = set(w_in.index)
    idx_q = set(w_q.index)
    stats = dict(match=0, mismatch=0)

    def f(key):
        date, shooter, value, inside = key
        if (date, shooter) not in idx_q:
            return None
        k = "FG2" if value == 2 else "FG3"
        q = np.array([w_q.loc[(date, shooter), f"{k}A_{b}"] for b in BANDS], int)
        i = (np.array([w_in.loc[(date, shooter), f"{k}A_{b}"] for b in BANDS], int)
             if (date, shooter) in idx_in else np.zeros(4, int))
        return i if inside else np.clip(q - i, 0, None)
    Q_in = place_keys(d4, P4, f, ["date", "shooter", "value", "inside"])
    for key, idx in d4.groupby(["date", "shooter", "value", "inside"]).indices.items():
        c = f(key)
        if c is not None and c.sum() > 0:
            stats["match" if c.sum() == len(idx) else "mismatch"] += len(idx)
    Q_q = place(d4, P4, w_q, "A")
    # the inside counts against the play-by-play's under-10-ft twos, per shooter-quarter
    res = {"A per quarter": per_shot(Q_q, t4, l4), "A per quarter, split at 10 ft": per_shot(Q_in, t4, l4),
           "play-by-play model alone": per_shot(P4, t4, l4)}
    tab = table(res, "A per quarter", g4[l4])
    tab.loc[len(tab)] = dict(method="attempts whose quarter-half group size equals the served count",
                             top1=stats["match"] / max(stats["match"] + stats["mismatch"], 1))
    return tab


if __name__ == "__main__":
    main()
