"""Question 4: do the site's counts of dribbles, touch time, catch-and-shoot / pull-up and the shot clock agree with
the 2014-15 log?  (The way pinning/q1_agree.py did it for the distance ranges.)

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f6_agree.py

Per shooter-quarter (dribbles, touch time; 3 dates) or shooter-game (catch-and-shoot and pull-up, 3 dates; shot
clock, 1 date) whose every play-by-play attempt is in the log: the served attempts in each range, twos and threes
apart, against the log's.  The range the site did not get asked for (7+ dribbles, touch 6+ s) is the play-by-play's
attempts less the others.  Several edge rules for the log are tried.

writes f6_agree.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import load as load_answer, table  # noqa: E402
from f1_pull import CLOCK, DATES, DRIBBLE, GENERAL, TOUCH  # noqa: E402
from fcommon import FIELDS, SHARED, load  # noqa: E402


def served(date, kind, keys, period_suffix):
    """{(player, key): (FG2A, FG3A)} for one date."""
    out = {}
    for k in keys:
        body = load_answer(f"2015/{date}/{kind}__{k}{period_suffix}")
        t = table(body)
        if t is None:
            raise SystemExit(f"missing answer {date} {kind} {k}{period_suffix}")
        for r in t.itertuples():
            out[(int(r.PLAYER_ID), k)] = (int(r.FG2A), int(r.FG3A))
    return out


def compare(log_counts, served_counts, n_shots):
    """log_counts, served_counts: arrays (units x cells).  Returns the agreement measures."""
    a, b = np.asarray(log_counts), np.asarray(served_counts)
    return dict(units=len(a), shots=int(n_shots), vector_exact=float((a == b).all(1).mean()),
                cell_exact=float((a == b).mean()), shots_misplaced=float(np.abs(a - b).sum() / 2 / n_shots),
                served_total_minus_log=int(b.sum() - a.sum()))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    gl = load_gamelog(2015, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    date_of = dict(zip(gl.GAME_ID, pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")))
    s = load(2015)
    s["date"] = s.game_id.map(date_of)
    s = s[s.date.isin(DATES)].copy()
    floor = pd.read_parquet(SHARED / "floor_2015_RS.parquet", columns=["game_id", "period", "person_id",
                                                                       "action_type", "shot_value"])
    floor = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    floor["date"] = floor.game_id.map(date_of)
    floor = floor[floor.date.isin(DATES)]
    pbp_q = floor.groupby(["date", "person_id", "period", "shot_value"]).size()
    pbp_g = floor.groupby(["date", "person_id", "shot_value"]).size()
    print(f"dates {DATES}: play-by-play attempts {len(floor)}, logged {len(s)}")

    rows = []
    d, t, c, ld = s.dribbles.to_numpy(), s.touch_time.to_numpy(), s.shot_clock.to_numpy(), s.log_dist.to_numpy()
    rules = {
        "dribbles": {"as logged": np.select([d == 0, d == 1, d == 2, d <= 6], [0, 1, 2, 3], 4)},
        "touch": {"under 2 / 2 to under 6 / 6+": np.select([t < 2, t < 6], [0, 1], 2),
                  "2 or under / over 2 to 6 / over 6": np.select([t <= 2, t <= 6], [0, 1], 2),
                  "rounded to whole seconds, under 2 / 2-5 / 6+": np.select([np.round(t) < 2, np.round(t) < 6],
                                                                            [0, 1], 2)},
        "general": {"10 ft+, 0 dribbles, touch 2 s or under / 10 ft+, 1+ dribbles":
                    np.select([(ld >= 10) & (d == 0) & (t <= 2), (ld >= 10) & (d >= 1)], [0, 1], 2),
                    "over 10 ft / over 10 ft": np.select([(ld > 10) & (d == 0) & (t <= 2), (ld > 10) & (d >= 1)],
                                                         [0, 1], 2),
                    "10 ft+, touch under 2 s / 10 ft+, 1+ dribbles":
                    np.select([(ld >= 10) & (d == 0) & (t < 2), (ld >= 10) & (d >= 1)], [0, 1], 2),
                    "10 ft+, 0 dribbles any touch / 10 ft+, 1+ dribbles":
                    np.select([(ld >= 10) & (d == 0), (ld >= 10) & (d >= 1)], [0, 1], 2)},
        "clock": {"24-22 = 22 or more ... 4-0 = under 4; missing = off":
                  np.where(np.isnan(c), 6, np.select([c >= 22, c >= 18, c >= 15, c >= 7, c >= 4], [0, 1, 2, 3, 4], 5)),
                  "24-22 = over 22 ... 4-0 = 4 or under; missing = off":
                  np.where(np.isnan(c), 6, np.select([c > 22, c > 18, c > 15, c > 7, c > 4], [0, 1, 2, 3, 4], 5))},
    }
    specs = {"dribbles": ("dribble", list(DRIBBLE), True, DATES, 5),
             "touch": ("touch", list(TOUCH), True, DATES, 3),
             "general": ("general", list(GENERAL), False, DATES, 3),
             "clock": ("clock", list(CLOCK), False, DATES[:1], 7)}
    for field, (kind, keys, by_quarter, dates, K) in specs.items():
        asked = len(keys)                      # the ranges asked; the last range (if not asked) is the remainder
        for rule, cls in rules[field].items():
            s["cls"] = cls
            units_log, units_srv, n = [], [], 0
            for date in dates:
                for q in (["1", "2", "3", "4"] if by_quarter else [""]):
                    sv = served(date, kind, keys, f"_q{q}" if q else "")
                    sub = s[s.date == date] if not q else s[(s.date == date) & (s.period == int(q))]
                    for shooter, g in sub.groupby("shooter"):
                        full = True
                        for v in (2, 3):
                            want = (pbp_q.get((date, shooter, int(q), v), 0) if q else
                                    pbp_g.get((date, shooter, v), 0))
                            full &= int((g.value == v).sum()) == int(want)
                        if not full:
                            continue
                        a, b = [], []
                        for vi, v in enumerate((2, 3)):
                            gv = g[g.value == v]
                            lc = np.bincount(gv.cls, minlength=K)
                            sc = np.array([sv.get((shooter, k), (0, 0))[vi] for k in keys])
                            if asked < K:
                                sc = np.append(sc, len(gv) - sc.sum())
                            else:
                                lc = lc[:asked]
                            a.append(lc)
                            b.append(sc)
                        units_log.append(np.concatenate(a))
                        units_srv.append(np.concatenate(b))
                        n += len(g)
            r = dict(field=field, rule=rule, grain="shooter-quarter" if by_quarter else "shooter-game",
                     dates=len(dates), **compare(units_log, units_srv, n))
            if field == "general":
                r["note"] = "cells: catch and shoot, pull-ups; under 10 ft and the rest not asked"
            rows.append(r)
            print(pd.DataFrame([r]).round(4).to_string(index=False), flush=True)
    # the distance ranges the same way, per shooter-quarter, on the pinning agent's 10 dates (its saved answers)
    full = load(2015)
    full["date"] = full.game_id.map(date_of)
    srv = pd.read_parquet(HERE.parent / "pinning" / "served_shooter_2015.parquet")
    srv = srv[srv.kind.str.match(r"^b(0_2|2_4|4_6|6p)_q[1-4]$")]
    qd = sorted(srv.date.unique())
    srv = srv.assign(band=srv.kind.str.rsplit("_q", n=1).str[0], q=srv.kind.str[-1].astype(int))
    key = {b: i for i, b in enumerate(["b0_2", "b2_4", "b4_6", "b6p"])}
    sv = {(r.date, r.q, int(r.player), key[r.band]): (int(r.FG2A), int(r.FG3A)) for r in srv.itertuples()}
    fl = pd.read_parquet(SHARED / "floor_2015_RS.parquet", columns=["game_id", "period", "person_id", "action_type",
                                                                    "shot_value"])
    fl = fl[fl.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    fl["date"] = fl.game_id.map(date_of)
    pq = fl[fl.date.isin(qd)].groupby(["date", "person_id", "period", "shot_value"]).size()
    sub = full[full.date.isin(qd) & (full.period <= 4)]
    a_, b_, n = [], [], 0
    single = []
    for (date, q, shooter), g in sub.groupby(["date", "period", "shooter"]):
        if not all(int((g.value == v).sum()) == int(pq.get((date, shooter, q, v), 0)) for v in (2, 3)):
            continue
        la, lb = [], []
        for vi, v in enumerate((2, 3)):
            gv = g[g.value == v]
            la.append(np.bincount(gv.c_range, minlength=4))
            lb.append(np.array([sv.get((date, q, shooter, k), (0, 0))[vi] for k in range(4)]))
        a_.append(np.concatenate(la))
        b_.append(np.concatenate(lb))
        n += len(g)
    r = dict(field="range", rule="[0,2) [2,4) [4,6) [6,inf), pinning's served answers", grain="shooter-quarter",
             dates=len(qd), **compare(a_, b_, n))
    rows.append(r)

    # one-shot shooter-quarters: the served range against the logged range, shot by shot
    for field, (kind, keys, by_quarter, dates, K) in specs.items():
        if not by_quarter:
            continue
        cls = rules[field][list(rules[field])[0]]
        s["cls"] = cls
        conf = np.zeros((K, K), int)
        for date in dates:
            for q in "1234":
                svq = served(date, kind, keys, f"_q{q}")
                sub = s[(s.date == date) & (s.period == int(q))]
                for shooter, g in sub.groupby("shooter"):
                    if len(g) != 1:
                        continue
                    v = int(g.value.iloc[0])
                    if pbp_q.get((date, shooter, int(q), 2), 0) + pbp_q.get((date, shooter, int(q), 3), 0) != 1:
                        continue
                    vi = 0 if v == 2 else 1
                    got = [sv_k for sv_k, k in enumerate(keys) if svq.get((shooter, k), (0, 0))[vi] == 1]
                    srv_cls = got[0] if got else len(keys)
                    conf[int(g.cls.iloc[0]), srv_cls] += 1
        single.append((field, conf))
        rows.append(dict(field=field, rule="one-shot shooter-quarters: served range = logged range",
                         grain="shot", dates=len(dates), units=int(conf.sum()), shots=int(conf.sum()),
                         vector_exact=float(np.trace(conf) / conf.sum())))
        print(field, "logged range (rows) against served range (columns):\n", conf)
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(HERE / "f6_agree.csv", index=False)
    with open(HERE / "f6_one_shot_confusion.txt", "w", encoding="utf-8") as f:
        for field, conf in single:
            f.write(f"{field}: rows the log's range, columns the site's range ({FIELDS[field]})\n{conf}\n\n")


if __name__ == "__main__":
    main()
