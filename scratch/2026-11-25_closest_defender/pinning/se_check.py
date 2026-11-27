"""Standard errors, clustered by game, of the headline gains in top-1 accuracy and chance of truth.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/se_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BANDS = ["b0_2", "b2_4", "b4_6", "b6p"]


def clustered(diff, game):
    g = pd.Series(diff).groupby(np.asarray(game)).sum()
    return float(np.sqrt(len(g)) * g.std() / len(diff))


bp = pd.read_parquet(HERE / "band_probs.parquet")
b = bp[bp.in_log].reset_index(drop=True)
t = b.band.to_numpy()
for x, y in [("A", "pbp"), ("B", "pbp"), ("J", "A")]:
    X = b[[f"{x}_{k}" for k in BANDS]].to_numpy()
    Y = b[[f"{y}_{k}" for k in BANDS]].to_numpy()
    d1 = (X.argmax(1) == t).astype(float) - (Y.argmax(1) == t)
    d2 = X[np.arange(len(t)), t] - Y[np.arange(len(t)), t]
    print(f"band {x} vs {y}: top-1 gain {d1.mean():+.4f} (se {clustered(d1, b.game_id):.4f}); chance of truth gain "
          f"{d2.mean():+.4f} (se {clustered(d2, b.game_id):.4f})")
dp = pd.read_parquet(HERE / "def_probs.parquet")
d = dp[dp.truth_slot >= 0].reset_index(drop=True)
s = d.truth_slot.to_numpy()
X = d[[f"A_{k}" for k in range(5)]].to_numpy()
Y = d[[f"prior_{k}" for k in range(5)]].to_numpy()
d1 = (X.argmax(1) == s).astype(float) - (Y.argmax(1) == s)
d2 = X[np.arange(len(s)), s] - Y[np.arange(len(s)), s]
print(f"defender A vs prior: top-1 gain {d1.mean():+.4f} (se {clustered(d1, d.game_id):.4f}); chance of truth gain "
      f"{d2.mean():+.4f} (se {clustered(d2, d.game_id):.4f})")
