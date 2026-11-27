"""The ceiling discounted for the site's reprocessing: simulated served counts, calibrated to the measured
disagreement, and the direct check on the dates whose served counts were pulled.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f7_noise.py

1. Per field, a noise model: each shot moves to a neighboring range with chance rho (ordinal fields: one range up
   or down; the shot clock's "off" never moves; catch-and-shoot / pull-up / other 10 ft+ swap among themselves, under
   10 ft never moves).  rho is set so that the simulated share of shots misplaced, at the grain it was measured on
   (f6_agree.csv), equals the measured share.
2. Check of the model on the distance ranges: the full-season solve with simulated served counts against the
   pinning agent's measured 68% (78% with the log's counts).
3. Direct: on the three pulled dates, dribbles and touch time solved with the served counts against the log's counts,
   same shots, same prior.
4. Full-season solves with simulated served counts, both seasons, for f4_make_recovered.py noisy.

writes f7_noise.csv, cache/noisy_<season>_<field>.npy
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import load as load_answer, table  # noqa: E402
from f1_pull import DATES, DRIBBLE, TOUCH  # noqa: E402
from fcommon import FIELDS, SHARED, load, own_counts, solve  # noqa: E402

CACHE = HERE / "cache"
RNG = np.random.default_rng(5)
GRAIN = {"range": "quarter", "dribbles": "quarter", "touch": "quarter", "general": "game", "clock": "game"}


def perturb(cls, field, rho, rng):
    out = cls.copy()
    move = rng.random(len(cls)) < rho
    K = len(FIELDS[field])
    if field == "general":
        far = cls != 2
        m = move & far
        others = {0: [1, 3], 1: [0, 3], 3: [0, 1]}
        pick = rng.integers(0, 2, len(cls))
        for c, alt in others.items():
            sel = m & (cls == c)
            out[sel] = np.array(alt)[pick[sel]]
        return out
    top = K - 2 if field == "clock" else K - 1        # the clock's "off" (last) never moves
    m = move & (cls <= top)
    step = np.where(rng.random(len(cls)) < 0.5, -1, 1)
    step = np.where(cls == 0, 1, np.where(cls == top, -1, step))
    out[m] = cls[m] + step[m]
    return out


def misplaced(s, cls, noisy, K, grain):
    keys = ["game_id", "shooter", "value"] + (["quarter"] if grain == "quarter" else [])
    d = pd.DataFrame({k: s[k].to_numpy() for k in keys})
    a = pd.get_dummies(pd.Series(cls)).reindex(columns=range(K), fill_value=0).astype(int)
    b = pd.get_dummies(pd.Series(noisy)).reindex(columns=range(K), fill_value=0).astype(int)
    ga = a.groupby([d[k] for k in keys]).sum()
    gb = b.groupby([d[k] for k in keys]).sum()
    return float(np.abs(ga.values - gb.values).sum() / 2 / len(s))


def calibrate(s, field, target):
    K = len(FIELDS[field])
    cls = s[f"c_{field}"].to_numpy()
    lo, hi = 0.0, 0.6
    for _ in range(18):
        mid = (lo + hi) / 2
        m = np.mean([misplaced(s, cls, perturb(cls, field, mid, np.random.default_rng(i)), K, GRAIN[field])
                     for i in range(3)])
        lo, hi = (mid, hi) if m < target else (lo, mid)
    return (lo + hi) / 2


def served_quarter_counts(date, kind, keys):
    out = {}
    for q in "1234":
        for j, k in enumerate(keys):
            t = table(load_answer(f"2015/{date}/{kind}__{k}_q{q}"))
            for r in t.itertuples():
                out.setdefault((int(r.PLAYER_ID), int(q)), {})[(j, 2)] = int(r.FG2A)
                out[(int(r.PLAYER_ID), int(q))][(j, 3)] = int(r.FG3A)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    agree = pd.read_csv(HERE / "f6_agree.csv")
    target = {"range": agree[(agree.field == "range") & agree.rule.str.startswith("[0,2)")].shots_misplaced.iloc[0],
              "dribbles": agree[(agree.field == "dribbles") & (agree.rule == "as logged")].shots_misplaced.iloc[0],
              "touch": agree[(agree.field == "touch") & agree.rule.str.startswith("under 2")].shots_misplaced.iloc[0],
              "general": agree[(agree.field == "general") & agree.rule.str.startswith("10 ft+, 0 dribbles, touch 2 s")]
              .shots_misplaced.iloc[0],
              "clock": agree[(agree.field == "clock") & agree.rule.str.startswith("24-22 = 22 or more")]
              .shots_misplaced.iloc[0]}
    s15, s14 = load(2015), load(2014)
    rows = []
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    gl = load_gamelog(2015, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    date_of = dict(zip(gl.GAME_ID, pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")))
    s15["date"] = s15.game_id.map(date_of)
    for field in FIELDS:
        K = len(FIELDS[field])
        rho = calibrate(s15, field, target[field])
        r = dict(field=field, measured_misplaced=target[field], grain=GRAIN[field], rho=rho)
        for season, s in ((2015, s15), (2014, s14)):
            cls = s[f"c_{field}"].to_numpy()
            P = np.load(CACHE / f"prior_{season}_{field}.npy")
            path = CACHE / f"noisy_{season}_{field}.npy"
            if path.exists():
                Q = np.load(path)
            else:
                noisy = perturb(cls, field, rho, np.random.default_rng(100 + season))
                Q = solve(s, P, own_counts(noisy, K))
                np.save(path, Q)
            Q0 = np.load(CACHE / f"solved_{season}_{field}.npy")
            r[f"top1_prior_{season}"] = (P.argmax(1) == cls).mean()
            r[f"top1_log_counts_{season}"] = (Q0.argmax(1) == cls).mean()
            r[f"top1_simulated_served_{season}"] = (Q.argmax(1) == cls).mean()
        rows.append(r)
        print(pd.DataFrame([r]).round(4).to_string(index=False), flush=True)

    # direct: the served counts on the three dates (quarters 1-4; overtime shots keep the log-count solve out)
    for field, kind, keys in (("dribbles", "dribble", list(DRIBBLE)), ("touch", "touch", list(TOUCH))):
        K = len(FIELDS[field])
        sub = s15[s15.date.isin(DATES) & (s15.period <= 4)].reset_index(drop=True)
        cls = sub[f"c_{field}"].to_numpy()
        P = np.load(CACHE / f"prior_2015_{field}.npy")[s15.date.isin(DATES).to_numpy() & (s15.period <= 4).to_numpy()]
        srv = {d: served_quarter_counts(d, kind, keys) for d in DATES}
        floor = pd.read_parquet(SHARED / "floor_2015_RS.parquet", columns=["game_id", "period", "person_id",
                                                                           "action_type", "shot_value"])
        floor = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])]
        pbp = floor.groupby(["game_id", "person_id", "period", "shot_value"]).size()

        def served_counts(key, idx):
            g, p, v, q = key
            d = date_of[g]
            c = np.array([srv[d].get((p, q), {}).get((j, v), 0) for j in range(len(keys))])
            return np.append(c, pbp.get((g, p, q, v), 0) - c.sum())

        Qs = solve(sub, P, served_counts)
        Ql = solve(sub, P, own_counts(cls, K))
        rows.append(dict(field=field, grain="direct, 3 dates, quarters 1-4", shots=len(sub),
                         top1_prior_2015=(P.argmax(1) == cls).mean(), top1_log_counts_2015=(Ql.argmax(1) == cls).mean(),
                         top1_served_counts_2015=(Qs.argmax(1) == cls).mean()))
        print(pd.DataFrame([rows[-1]]).round(4).to_string(index=False), flush=True)
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(HERE / "f7_noise.csv", index=False)


if __name__ == "__main__":
    main()
