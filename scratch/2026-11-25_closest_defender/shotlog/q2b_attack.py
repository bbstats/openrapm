"""Question 2, attacked: the best pre-result proxy (box_bio_pair) held out by SHOOTER instead of by game (does it
carry to shooters it never saw?), and a placebo with the pair events shuffled among the five defenders of each shot.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q2b_attack.py > out/q2b.txt
"""
import numpy as np
import pandas as pd

import q2_proxy as q
from common import group_folds

L, y, n = q.L, q.y, q.n


def scored(p, label):
    r = q.score(p, label)[0]
    print(f"{label:60s} top1 {r['top1']:.4f}  mean p {r['mean_p_true']:.4f}  log loss {r['log_loss']:.4f}", flush=True)


cols = q.SETS["box_bio_pair"]
# placebo: shuffle the pair columns among the five candidates of each shot
rng = np.random.default_rng(7)
perm = np.argsort(rng.random((n, 5)), 1)
saved = L[q.PAIR].copy()
for c in q.PAIR:
    v = L[c].to_numpy().reshape(n, 5)
    L[c] = v[np.arange(n)[:, None], perm].ravel()
scored(q.fit_predict(cols), "placebo: pair events shuffled among the five")
for c in q.PAIR:
    L[c] = saved[c].to_numpy()
# hold out by shooter
q.folds5 = group_folds(L.shooter.astype(str))
L["game_id_saved"] = L.game_id
L["game_id"] = L.shooter.astype(str)      # the inner early-stopping split groups by this column too
scored(q.fit_predict(cols), "box_bio_pair held out by shooter")
