"""Stage 4: dribbles and touch time per game, solved truth-free from the served counts, exactly as the ranges.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/fields.py <season>

Counts: data/tracking/fields_counts/<season>/<date>/dribble__<d0|d1|d2|d3_6|d7p>.json and
touch__<t_lt2|t2_6|t6p>.json, the whole game, a shooter's twos and threes by range (the site's ranges: 0, 1, 2, 3-6,
7+ dribbles; touch under 2 s, 2-6 s, 6+ s).  A date counts when its 8 files exist and its range counts are in the
season run.  One more outcome, "no range", takes any shortfall against the play-by-play's attempts, as for the
distance ranges; it is never a make-model input (its shortfall follows shot volume, placebo2.py).

For each field: the truth-free prior (forced shots, then repeated until settled, cross-fitted by game) on the inputs F,
each shot placed given its game's counts.  2014-15: the placed range scored against the log (the site's rules,
fields/fcommon.py site_classes; the log's raw touch time is only the score, never an input).  Then the make model held
out by game, ON TOP of the distance-range chances: every set holds the play-by-play inputs, the truth-free range
chances, and the shooter's attempts of that value in that quarter and in that game.  Placebos: each shooter-game's
counts from another date's shooter-game with the same numbers of twos and threes; and each shooter's counts from his
own next game.

writes out/<tag>_fields_*.csv and cache/<tag>_<field>_*.parquet
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import CACHE, ROOT, Groups, clustered_se  # noqa: E402
from bands import em_model  # noqa: E402
from make import base_logit, chances_inputs, inter, layer  # noqa: E402
from season_run import TRUTH_LOG, load_mat, save_mat, say, season_set, shuffle_across_dates, tag_of  # noqa: E402

FC = ROOT / "data" / "tracking" / "fields_counts"
from base import OUT  # noqa: E402
SPEC = {"dribble": ["d0", "d1", "d2", "d3_6", "d7p"], "touch": ["t_lt2", "t2_6", "t6p"]}


def complete(season, date):
    d = FC / str(season) / date
    return all((d / f"{f}__{k}.json").exists() for f, ks in SPEC.items() for k in ks)


def counts(season, date, field):
    path = CACHE / f"fields_{season}" / f"{date}_{field}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    path.parent.mkdir(exist_ok=True)
    rows = []
    for k in SPEC[field]:
        with open(FC / str(season) / date / f"{field}__{k}.json", encoding="utf-8") as f:
            body = json.loads(json.load(f)["text"])
        s = body["resultSets"][0]
        t = pd.DataFrame(s["rowSet"], columns=s["headers"])
        for v in (2, 3):
            rows.append(pd.DataFrame({"player": t.PLAYER_ID.astype("int64"), "value": v, "cls": k,
                                      "n": t[f"FG{v}A"].fillna(0).astype(float)}))
    t = pd.concat(rows).pivot_table(index=["player", "value"], columns="cls", values="n", aggfunc="sum",
                                    fill_value=0).reindex(columns=SPEC[field], fill_value=0).reset_index()
    t.insert(0, "qkey", date)
    t = t[t[SPEC[field]].sum(1) > 0]
    t.to_parquet(path, index=False)
    return t


def site_class(day, field):
    """The site's range of each logged shot, by the fields agent's rules; -1 where not logged."""
    lg = day.in_log.to_numpy()
    if field == "dribble":
        d = day.dribbles.to_numpy()
        c = np.select([d == 0, d == 1, d == 2, d <= 6], [0, 1, 2, 3], 4)
    else:
        t = day.touch_time.to_numpy()
        c = np.select([t < 2, t < 6], [0, 1], 2)
    ok = lg & ~np.isnan(day.dribbles.to_numpy() if field == "dribble" else day.touch_time.to_numpy())
    return np.where(ok, c, -1)


def next_game(sv, field):
    """Placebo: each shooter's counts for a date taken from his next date in the season (his last from his first)."""
    out = []
    for p, g in sv.groupby("player"):
        ds = sorted(g.qkey.unique())
        if len(ds) < 2:
            continue
        nxt = dict(zip(ds, ds[1:] + ds[:1]))
        h = g.copy()
        h["qkey"] = h.qkey.map({v: k for k, v in nxt.items()})     # date d gets the counts of nxt[d]
        out.append(h)
    return pd.concat(out, ignore_index=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    run(int(sys.argv[1]))


def run(season, require_complete=False):
    """Returns the tag of the files written (out/<tag>_fields_*.csv).  require_complete: stop if any of the season
    run's dates lacks its 8 per-game files."""
    T0 = time.time()
    full, sv_r, de, dates, _ = season_set(season)
    tag = tag_of(season, dates)
    fdates = [d for d in dates if complete(season, d)]
    say(f"{season}: {len(fdates)} of the season run's {len(dates)} dates have all 8 per-game files")
    if require_complete and len(fdates) < len(dates):
        raise SystemExit(f"dribble and touch counts not complete: {len(dates) - len(fdates)} dates missing")
    if not fdates:
        say("no dribble and touch counts yet")
        return None
    keep = full.date.isin(fdates).to_numpy()
    day = full[keep].reset_index(drop=True)
    ftag = f"{tag}_f{len(fdates)}"
    Qr = load_mat(CACHE / f"{tag}_em_Q.parquet")[keep]
    Pr = load_mat(CACHE / f"{tag}_em_P.parquet")[keep]
    rows, place_rows = [], []
    sols = {}
    for field, cols in SPEC.items():
        sv = pd.concat([counts(season, d, field) for d in fdates], ignore_index=True)
        G = Groups(day, sv, key="date", cols=cols)
        n = day.groupby(["date", "shooter", "value"]).size()
        c = sv.set_index(["qkey", "player", "value"])[cols].sum(1)
        c.index.names = ["date", "shooter", "value"]
        j = pd.concat([n.rename("n"), c.rename("c")], axis=1).fillna(0)
        j = j[j.n > 0]
        forced = G.forced()
        place_rows.append(dict(field=field, check="shooter-game-values whose ranges equal his attempts",
                               value=float((j.c == j.n).mean())))
        place_rows.append(dict(field=field, check="share of attempts with no range",
                               value=float((j.n - j.c).clip(lower=0).sum() / j.n.sum())))
        place_rows.append(dict(field=field, check="share of attempts forced outright", value=float(forced.mean())))
        pq = CACHE / f"{ftag}_{field}_Q.parquet"
        if not pq.exists():
            def on_iter(it, P, Q, ll, secs):
                say(f"  {field} repeat {it}: count log likelihood {ll:.1f} [{secs:.0f}s placing]")
            h = em_model(day, G, iters=5, init="forced", on_iter=on_iter)
            P, Q, _ = h[-1]
            save_mat(CACHE / f"{ftag}_{field}_P.parquet", P, "p")
            save_mat(pq, Q, "q")
            rng = np.random.default_rng(31)
            save_mat(CACHE / f"{ftag}_{field}_Q_same.parquet",
                     Groups(day, shuffle_across_dates(day.assign(qkey=day.date), sv, rng), key="date",
                            cols=cols).place(P)[0], "q")
            save_mat(CACHE / f"{ftag}_{field}_Q_next.parquet",
                     Groups(day, next_game(sv, field), key="date", cols=cols).place(P)[0], "q")
            say(f"{field} placed, with both placebos")
        P = load_mat(CACHE / f"{ftag}_{field}_P.parquet")
        sols[field] = dict(P=P, Q=load_mat(pq), same=load_mat(CACHE / f"{ftag}_{field}_Q_same.parquet"),
                           next=load_mat(CACHE / f"{ftag}_{field}_Q_next.parquet"))
        # served mix against the settled model's mix
        tot = np.zeros(G.k)
        for idx, cc, ex in G.items:
            if cc is not None:
                tot += cc
        place_rows.append(dict(field=field, check="served mix", value=str(np.round(tot / tot.sum(), 4))))
        place_rows.append(dict(field=field, check="settled model's mean prior", value=str(np.round(P.mean(0), 4))))
        if season in TRUTH_LOG:
            truth = site_class(day, field)
            has = np.ones(len(day), bool)
            for idx, cc, ex in G.items:
                if cc is None:
                    has[idx] = False
            m = (truth >= 0) & has
            for nm, M in [("prior alone", P), ("placed per game", sols[field]["Q"]),
                          ("PLACEBO same attempts, another date", sols[field]["same"]),
                          ("PLACEBO his own next game", sols[field]["next"])]:
                Mk = M[:, :len(cols)] / M[:, :len(cols)].sum(1, keepdims=True)
                top = (Mk[m].argmax(1) == truth[m]).astype(float)
                pt = np.clip(Mk[m, truth[m]], 1e-6, 1)
                rows.append(dict(field=field, method=nm, shots=int(m.sum()), top1=top.mean(),
                                 top1_se=clustered_se(top - top.mean(), day.game_id.to_numpy()[m]),
                                 chance=pt.mean(), log_loss=-np.log(pt).mean()))
            for nm, mm in [("forced outright", m & forced), ("not forced", m & ~forced)]:
                Mk = sols[field]["Q"][:, :len(cols)]
                rows.append(dict(field=field, method=f"placed per game, {nm}", shots=int(mm.sum()),
                                 top1=float((Mk[mm].argmax(1) == truth[mm]).mean())))
    pc = pd.DataFrame(place_rows)
    pc.to_csv(OUT / f"{ftag}_fields_checks.csv", index=False)
    say("counts and solve:\n" + pc.to_string(index=False))
    if rows:
        sc = pd.DataFrame(rows)
        sc.to_csv(OUT / f"{ftag}_fields_scores.csv", index=False)
        say("against the log:\n" + sc.round(4).to_string(index=False))

    # ------------------------------------------------ make model, on top of the range chances
    off = base_logit(None, day)
    nq = day.groupby(["qkey", "shooter", "value"]).action_number.transform("size").to_numpy(float)
    ng = day.groupby(["date", "shooter", "value"]).action_number.transform("size").to_numpy(float)
    vol = inter(np.column_stack([np.log1p(nq), nq == 1, np.log1p(ng), ng == 1]).astype(float), day)
    base = np.column_stack([chances_inputs(Pr, day, no_range=False), vol, chances_inputs(Qr, day, no_range=False),
                            chances_inputs(sols["dribble"]["P"], day, no_range=False),
                            chances_inputs(sols["touch"]["P"], day, no_range=False)])

    def ch(Q):
        Q = Q[:, :-1] / np.clip(Q[:, :-1].sum(1, keepdims=True), 1e-12, None)   # "no range" dropped
        return inter(Q[:, :-1], day)                                          # last range dropped (adds to 1)
    sets = {"play-by-play + range chances (and both fields' prior chances, the attempts that quarter and game)":
            base,
            "+ dribble chances": np.column_stack([base, ch(sols["dribble"]["Q"])]),
            "+ touch chances": np.column_stack([base, ch(sols["touch"]["Q"])]),
            "+ dribble and touch chances": np.column_stack([base, ch(sols["dribble"]["Q"]), ch(sols["touch"]["Q"])]),
            "PLACEBO both, another date's shooter-game with the same attempts": np.column_stack(
                [base, ch(sols["dribble"]["same"]), ch(sols["touch"]["same"])]),
            "PLACEBO both, his own next game's counts": np.column_stack(
                [base, ch(sols["dribble"]["next"]), ch(sols["touch"]["next"])]),
            # his own next game's counts carry his habits; this set less the one above is what THIS game's counts
            # add beyond them (the simulation's "per game over season totals")
            "+ dribble and touch chances, on top of his own next game's": np.column_stack(
                [base, ch(sols["dribble"]["next"]), ch(sols["touch"]["next"]), ch(sols["dribble"]["Q"]),
                 ch(sols["touch"]["Q"])])}
    if season in TRUTH_LOG:
        lg = day.in_log.to_numpy() & ~np.isnan(day.dribbles.to_numpy()) & ~np.isnan(day.touch_time.to_numpy())
        for field, K in [("dribble", 5), ("touch", 3)]:
            t = site_class(day, field)
            oh = np.zeros((len(day), K))
            oh[np.where(lg)[0], t[lg]] = 1
            sets[f"true {field} range"] = np.column_stack([base, inter(oh[:, :-1], day)])
        sets["true dribble and touch ranges"] = np.column_stack([sets["true dribble range"],
                                                                 sets["true touch range"][:, base.shape[1]:]])
    else:
        lg = np.ones(len(day), bool)
    d2 = day[lg].reset_index(drop=True)
    parts = []
    for nm, m in [("all", np.ones(lg.sum(), bool)), ("twos", (d2.value == 2).to_numpy()),
                  ("threes", (d2.value == 3).to_numpy())]:
        sub = d2[m].reset_index(drop=True)
        t, per = layer(sub, off[lg][m], {k: v[lg][m] for k, v in sets.items()})
        dd = per["PLACEBO both, his own next game's counts"] - \
            per["+ dribble and touch chances, on top of his own next game's"]
        t.loc[len(t)] = dict(inputs="= this game's dribble and touch counts beyond his own next game's",
                             shots=len(sub), gain=dd.mean(), gain_se_by_game=clustered_se(dd, sub.game_id))
        parts.append(t.assign(subset=nm))
    mk = pd.concat(parts, ignore_index=True)
    mk.to_csv(OUT / f"{ftag}_fields_make.csv", index=False)
    say("make model on top of the range chances:\n" +
        mk[["subset", "inputs", "shots", "log_loss", "gain", "gain_se_by_game"]].round(5).to_string(index=False))
    say(f"done in {time.time() - T0:.0f}s")
    return ftag


if __name__ == "__main__":
    main()
