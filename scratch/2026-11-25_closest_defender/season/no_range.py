"""What are the attempts the site gives no closest-defender range, and is "no range" tied to the result?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/no_range.py <season>

A shooter-quarter-value group "falls short" when its four served ranges add up to fewer than its play-by-play
attempts; the shortfall is the number of its attempts with no range.  Which of the group's attempts they are is not
served: the solve's "no range" chance per shot is that guess.  So the honest test is by group:
  - shots in groups that fall short, against shots in groups that do not, on things known before the result
    (location, distance, putback, the last 3 seconds of a period by the clock of the row before the shot) and on
    things known after it (blocked, made, makes over the play-by-play's expectation);
  - per group: makes over expectation regressed on the shortfall, holding the group's size.
Groups whose shooter has no counts at all that quarter (a game the site lacks) are left out.

writes out/<season>_no_range.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import BANDS, CACHE, clustered_se  # noqa: E402
from make import base_logit  # noqa: E402
from season_run import load_mat, season_set  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    season = int(sys.argv[1])
    day, sv, de, dates, _ = season_set(season)
    tag = f"{season}_{len(dates)}d"
    n = day.groupby(["qkey", "shooter", "value"]).action_number.transform("size").to_numpy()
    svs = sv.set_index(["qkey", "player", "value"])[BANDS].sum(1)
    key = pd.MultiIndex.from_arrays([day.qkey, day.shooter, day.value])
    served = svs.reindex(key).fillna(-1).to_numpy()
    counted = served >= 0
    short = counted & (served < n)
    shortfall = np.where(short, n - served, 0)
    off = base_logit(None, day)
    exp = 1 / (1 + np.exp(-off))
    day = day.assign(n=n, short=short, shortfall=shortfall, exp=exp, resid=day.made - exp,
                     blocked=(day.blocker_id > 0).astype(float), putback=(day.context == "putback").astype(float),
                     last3=(day.prev_clock <= 3).astype(float), rim=(day.spot == "rim").astype(float),
                     three=(day.value == 3).astype(float))
    Q = load_mat(CACHE / f"{tag}_em_Q.parquet")
    P = load_mat(CACHE / f"{tag}_em_P.parquet")
    day["p_none_placed"] = Q[:, 4]
    day["p_none_prior"] = P[:, 4]
    d = day[counted]
    rows = []
    for nm, m in [("groups that fall short", d.short), ("groups that do not", ~d.short)]:
        g = d[m]
        rows.append(dict(shots=nm, attempts=len(g), share_of_attempts=len(g) / len(d),
                         rim=g.rim.mean(), three=g.three.mean(), shot_dist=g.shot_dist.mean(), putback=g.putback.mean(),
                         last3_seconds=g.last3.mean(), group_size=g.n.mean(),
                         AFTER_blocked=g.blocked.mean(), AFTER_made=g.made.mean(), expected=g.exp.mean(),
                         AFTER_made_minus_expected=g.resid.mean(),
                         se=clustered_se(g.resid - g.resid.mean(), g.game_id)))
    # the solve's guess of which shots: weighted by the placed no-range chance
    w = d.p_none_placed.to_numpy()
    rows.append(dict(shots="weighted by the solve's no-range chance", attempts=float(w.sum()),
                     share_of_attempts=w.sum() / len(d),
                     **{c: float((d[col] * w).sum() / w.sum()) for c, col in
                        [("rim", "rim"), ("three", "three"), ("shot_dist", "shot_dist"), ("putback", "putback"),
                         ("last3_seconds", "last3"), ("group_size", "n"), ("AFTER_blocked", "blocked"),
                         ("AFTER_made", "made"), ("expected", "exp"), ("AFTER_made_minus_expected", "resid")]}))
    t = pd.DataFrame(rows)
    print(t.round(4).T.to_string())
    # per group: makes over expectation against the shortfall, the group's size held
    gr = d.groupby(["qkey", "shooter", "value"]).agg(game=("game_id", "first"), n=("n", "first"),
                                                      k=("shortfall", "first"), resid=("resid", "sum"),
                                                      blocked=("blocked", "sum"), putback=("putback", "sum"),
                                                      last3=("last3", "sum"), rim=("rim", "sum")).reset_index()
    import statsmodels.api as sm
    X = pd.get_dummies(gr.n.clip(upper=8).astype(str), prefix="n", drop_first=True).astype(float)
    X["shortfall"] = gr.k.astype(float)
    X["value3"] = (gr.value == 3).astype(float)
    reg = []
    for ycol, label in [("resid", "AFTER: makes over expectation"), ("blocked", "AFTER: blocked attempts"),
                        ("putback", "putbacks"), ("last3", "attempts in the last 3 seconds"),
                        ("rim", "rim attempts")]:
        mdl = sm.OLS(gr[ycol].astype(float), sm.add_constant(X)).fit(cov_type="cluster",
                                                                      cov_kwds={"groups": gr.game})
        reg.append(dict(outcome=f"{label}, per group", per_no_range_attempt=mdl.params["shortfall"],
                        se=mdl.bse["shortfall"], groups=len(gr), groups_short=int((gr.k > 0).sum())))
    reg = pd.DataFrame(reg)
    print(reg.round(4).to_string(index=False))
    # the prior's no-range chance by location and how the possession reached the shot
    pr = day[counted].groupby(["spot"]).p_none_prior.mean().rename("prior no-range chance by location")
    pc = day[counted].groupby(["context"]).p_none_prior.mean().rename("prior no-range chance by context")
    print(pr.round(4).to_string())
    print(pc.round(4).to_string())
    out = pd.concat([t.assign(part="shots"), reg.assign(part="per group")], ignore_index=True)
    out.to_csv(HERE / "out" / f"{season}_no_range.csv", index=False)


if __name__ == "__main__":
    main()
