"""Range scores with no noise table (nothing from the log but the scoring itself), and the defender's log loss with
the prior mixed back at 0.2 (the share stage 1 chose on other dates), whole 2014-15 season.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/raw_scores_2015.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from base import CACHE, D, clustered_se  # noqa: E402
import defender as dfn  # noqa: E402
from season_run import load_mat, season_set  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
day, sv, de, dates, _ = season_set(2015)
tag = f"2015_{len(dates)}d"
per = pd.read_parquet(HERE / "out" / f"{tag}_per_shot.parquet")
assert (per.action_number.to_numpy() == day.action_number.to_numpy()).all()
m = day.in_log.to_numpy() & per.has_counts.to_numpy()
truth = day.band.to_numpy()
games = day.game_id.to_numpy()
rows = []
for name, Q in [("truth-free, placed per quarter", load_mat(CACHE / f"{tag}_em_Q.parquet")),
                ("prior from the 2014-15 log, other games, placed", load_mat(CACHE / f"{tag}_ownlog_Q.parquet")),
                ("PLACEBO truth-free, counts moved to another quarter",
                 load_mat(CACHE / f"{tag}_em_Q_placebo.parquet"))]:
    Q4 = Q[:, :4] / Q[:, :4].sum(1, keepdims=True)
    pt = np.clip(Q4[m, truth[m]], 1e-6, 1)
    top = (Q4[m].argmax(1) == truth[m]).astype(float)
    rows.append(dict(method=name, shots=int(m.sum()), top1=top.mean(), top1_se=clustered_se(top - top.mean(), games[m]),
                     chance=pt.mean(), log_loss=-np.log(pt).mean()))
print("range, raw (no noise table):")
print(pd.DataFrame(rows).round(4).to_string(index=False))

X = pd.concat([pd.read_parquet(CACHE / f"{tag}_defender" / f"{d}.parquet") for d in dates], ignore_index=True)
X = day[["game_id", "action_number"]].merge(X, on=["game_id", "action_number"], how="left")
on = dfn.trainable(day) & per.has_counts.to_numpy()
slot = np.argmax(day[D].to_numpy() == day.def_id.to_numpy()[:, None], axis=1)
X0 = X[[f"prior{j}" for j in range(5)]].to_numpy()
XF = X[[f"fit{j}" for j in range(5)]].to_numpy()
XF = XF / XF.sum(1, keepdims=True)
rows = []
for e in (0.0, 0.1, 0.2, 0.3):
    V = (1 - e) * XF + e * X0
    pt = np.clip(V[on, slot[on]], 1e-6, 1)
    for sp in ["all", "rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]:
        mm = np.ones(on.sum(), bool) if sp == "all" else (day.spot.to_numpy()[on] == sp)
        rows.append(dict(prior_share=e, spot=sp, top1=(V[on].argmax(1) == slot[on])[mm].mean(), chance=pt[mm].mean(),
                         log_loss=-np.log(pt[mm]).mean()))
t = pd.DataFrame(rows)
print("defender, the prior mixed back:")
print(t.pivot_table(index="spot", columns="prior_share", values=["top1", "chance", "log_loss"], sort=False)
      .round(4).to_string())
