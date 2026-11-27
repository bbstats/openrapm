"""Per-quarter counts against whole-game counts, on the one date pulled both ways (2014-10-29).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q7_quarters.py

The same puzzle is solved twice on the same shots: once with the game's counts, once with each quarter's counts
(overtime gets the game's counts less the four quarters').  Shooter side: band per shot, A attempts only and B with
makes.  Defender side: closest defender per shot, A.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BANDS, PBP_FEATURES, load_shots, score, served_dates, split  # noqa: E402
from pull import chosen_dates  # noqa: E402
from q2_bands import fit_band_model, place, served_counts  # noqa: E402
from q3_defender import CATS, D, fit_membership, fit_prior, prior_probs, run_ipf, served_dict  # noqa: E402

DATE = chosen_dates()[0]


def quarter_key(day):
    return np.where(day.period <= 4, DATE + "|q" + day.period.astype(int).astype(str), DATE + "|OT")


def shooter_quarters(day):
    sh = pd.read_parquet(HERE / "served_shooter_2015.parquet")
    sh = sh[(sh.date == DATE) & sh.kind.str.contains("_q")]
    sh = sh.assign(band=sh.kind.str.rsplit("_q", n=1).str[0], q=sh.kind.str.rsplit("_q", n=1).str[1])
    sh = sh[sh.band.isin(["b0_2", "b2_4", "b4_6"])]
    rows = []
    pb = day.assign(two=(day.value == 2).astype(int), three=(day.value == 3).astype(int),
                    m2=((day.value == 2) & (day.made == 1)).astype(int),
                    m3=((day.value == 3) & (day.made == 1)).astype(int))
    pq = pb.groupby(["qkey", "shooter"])[["two", "three", "m2", "m3"]].sum()
    whole = served_counts([DATE])
    for (qk, shooter), tot in pq.iterrows():
        rec = {"date": qk, "player": shooter}
        if qk.endswith("OT"):
            continue
        q = qk.split("|q")[1]
        got = sh[(sh.q == q) & (sh.player == shooter)].set_index("band")
        for k, a, m in [("FG2", "two", "m2"), ("FG3", "three", "m3")]:
            sa = sm = 0
            for b in ["b0_2", "b2_4", "b4_6"]:
                va = int(got.loc[b, f"{k}A"]) if b in got.index else 0
                vm = int(got.loc[b, f"{k}M"]) if b in got.index else 0
                rec[f"{k}A_{b}"], rec[f"{k}M_{b}"] = va, vm
                sa, sm = sa + va, sm + vm
            rec[f"{k}A_b6p"], rec[f"{k}M_b6p"] = int(tot[a]) - sa, int(tot[m]) - sm
        rows.append(rec)
    w = pd.DataFrame(rows).set_index(["date", "player"])
    # overtime: the game's counts less the quarters'
    ot = []
    for shooter in day[day.period > 4].shooter.unique():
        if (DATE, shooter) not in whole.index:
            continue
        r = whole.loc[(DATE, shooter)].copy()
        for q in "1234":
            key = (f"{DATE}|q{q}", shooter)
            if key in w.index:
                r = r - w.loc[key].reindex(r.index).fillna(0)
        ot.append(pd.Series(r.values, index=r.index, name=(f"{DATE}|OT", shooter)))
    if ot:
        o = pd.DataFrame(ot)
        o.index = pd.MultiIndex.from_tuples(o.index, names=["date", "player"])
        w = pd.concat([w, o])
    neg = (w < 0).any(axis=1).sum()
    print(f"shooter quarter rows {len(w)}, rows with a negative 6+ ft count (quarters disagree) {neg}")
    return w.clip(lower=0).fillna(0).astype(int).reindex(columns=whole.columns, fill_value=0)


def defender_quarters(day):
    de = pd.read_parquet(HERE / "served_defender_2015.parquet")
    de = de[(de.date == DATE)]
    whole = served_dict([DATE])[DATE]
    out = {}
    for q in "1234":
        part = de[de.cat.str.endswith(f"_q{q}")]
        d = {}
        for r in part.itertuples():
            d[(r.player, r.cat.rsplit("_q", 1)[0])] = (float(r.dfga), float(r.dfgm))
        for p in {k[0] for k in d}:
            ov, two = d.get((p, "overall"), (0, 0)), d.get((p, "two"), (0, 0))
            d[(p, "three")] = (ov[0] - two[0], ov[1] - two[1])
        out[f"{DATE}|q{q}"] = d
    ot = {}
    for (p, c), (a, m) in whole.items():
        sa = sum(out[f"{DATE}|q{q}"].get((p, c), (0, 0))[0] for q in "1234")
        sm = sum(out[f"{DATE}|q{q}"].get((p, c), (0, 0))[1] for q in "1234")
        ot[(p, c)] = (max(a - sa, 0), max(m - sm, 0))
    out[f"{DATE}|OT"] = ot
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    s = load_shots()
    bio = pd.read_parquet(HERE / "bio.parquet").drop_duplicates("player").set_index("player")
    dates = served_dates()
    train, _ = split(s, dates)
    day = s[s.date == DATE].reset_index(drop=True)
    day["qkey"] = quarter_key(day)
    lg = day.in_log.to_numpy()
    truth = day.band.to_numpy()
    P = fit_band_model(train, PBP_FEATURES).predict(day[PBP_FEATURES])
    w_game = served_counts([DATE])
    w_q = shooter_quarters(day)
    rows = []
    for mode in ("A", "B"):
        Qg, _ = place(day, P, w_game, mode)
        dq = day.assign(date=day.qkey)
        Qq, st = place(dq, P, w_q, mode)
        for name, Q in [(f"band {mode}: game counts", Qg), (f"band {mode}: quarter counts", Qq)]:
            rows.append(dict(method=name, **score(Q[lg, truth[lg]], Q[lg].argmax(1) == truth[lg])))
    rows.append(dict(method="band: play-by-play model alone", **score(P[lg, truth[lg]], P[lg].argmax(1) == truth[lg])))
    tr = train[train.valid & (train[D].to_numpy() == train.def_id.to_numpy()[:, None]).any(1)]
    X0 = prior_probs(fit_prior(tr, bio), day, bio)
    mem = fit_membership(tr)(day)
    cands = day[D].to_numpy()
    slot = np.argmax(cands == day.def_id.fillna(-1).to_numpy()[:, None], axis=1)
    on = (cands == day.def_id.fillna(-1).to_numpy()[:, None]).any(1) & lg & day.valid.to_numpy()
    Xg = run_ipf(day, X0, mem, served_dict([DATE]), "A")
    Xq = run_ipf(day.assign(date=day.qkey), X0, mem, defender_quarters(day), "A")
    for name, X in [("defender: prior alone", X0), ("defender A: game counts", Xg),
                    ("defender A: quarter counts", Xq)]:
        rows.append(dict(method=name, **score(X[on, slot[on]], X[on].argmax(1) == slot[on])))
    r = pd.DataFrame(rows)
    print(f"date {DATE}: games {day.game_id.nunique()}, logged shots {lg.sum()}")
    print(r.round(4).to_string(index=False))
    r.to_csv(HERE / "q7_quarters.csv", index=False)


if __name__ == "__main__":
    main()
