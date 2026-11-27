"""The lead's own check of the 2025-26 result: does a separate make model see the gain from the range chances?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/season_check_2026.py

2025-26 has no per-shot truth, so only the make model can be checked.  Reads the per-shot chances the `season` agent
saved (season/out/2026_164d_per_shot.parquet) and the pipeline's own per-shot table, and compares the held-out log
loss of a plain LightGBM make model with and without the four range chances.  The play-by-play side holds the
shooter and his attempts of that value in that quarter, the two things the chances could carry that are not
tracking.  Five groups of games; the standard error is over games.  A second comparison gives each shot the chances
of another shot of the same shooter-season, value and location group, picked at random: if the gain came from who
shoots and from where, it would survive that; it should not.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from openrapm.data.config import load_config
from openrapm.data.creation_counts import season_shots

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
CHANCES = ["free_b0_2", "free_b2_4", "free_b4_6", "free_b6p"]

per_shot = pd.read_parquet(BASE / "season" / "out" / "2026_164d_per_shot.parquet")
shots, _ = season_shots(2026, load_config())
shots = shots[shots.phase == "RS"] if "phase" in shots.columns else shots
both = per_shot.merge(shots[["game_id", "action_number", "period", "x", "y", "context"]],
                      on=["game_id", "action_number"], how="inner")
both = both[both.has_counts.astype(bool)].reset_index(drop=True)
print(f"attempts with counts: {len(both)} in {both.game_id.nunique()} games")

feet = np.hypot(both.x.to_numpy(), both.y.to_numpy()) / 10.0
quarter = np.minimum(both.period.to_numpy(), 5)
volume = both.assign(quarter=quarter).groupby(["game_id", "shooter", "quarter", "value"]).made.transform("size")
frame = pd.DataFrame({
    "spot": both.spot.astype("category").cat.codes.to_numpy(),
    "context": both.context.astype("category").cat.codes.to_numpy(),
    "value": both.value.to_numpy(),
    "distance": np.where(feet < 6, 3.0, np.where(feet < 10, 8.0, feet)),
    "attempts_this_quarter": volume.to_numpy(),
    "shooter": both.shooter.astype("category").cat.codes.to_numpy(),
})
rng = np.random.default_rng(0)
shuffled = both[CHANCES].to_numpy().copy()
for _, rows in both.groupby(["shooter", "value", "spot"]).indices.items():
    shuffled[rows] = shuffled[rng.permutation(rows)]
extras = {
    "play-by-play only": pd.DataFrame(index=frame.index),
    "range chances": both[CHANCES],
    "another of his shots' chances": pd.DataFrame(shuffled, columns=CHANCES),
}
made, games = both.made.to_numpy(), both.game_id.to_numpy()
losses = {}
for name, extra in extras.items():
    features = pd.concat([frame, extra.reset_index(drop=True)], axis=1)
    loss = np.zeros(len(features))
    for fit_rows, score_rows in GroupKFold(n_splits=5).split(features, made, games):
        model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=3, verbose=-1,
                                   cat_smooth=50)
        model.fit(features.iloc[fit_rows], made[fit_rows], categorical_feature=["spot", "context", "shooter"])
        p = np.clip(model.predict_proba(features.iloc[score_rows])[:, 1], 1e-6, 1 - 1e-6)
        loss[score_rows] = -(made[score_rows] * np.log(p) + (1 - made[score_rows]) * np.log(1 - p))
    losses[name] = loss
    print(f"{name:32s} held-out log loss {loss.mean():.5f}")

base = losses["play-by-play only"]
print("\ngain over play-by-play only, a shot; standard error over games")
for name in ("range chances", "another of his shots' chances"):
    difference = pd.Series(base - losses[name])
    grouped = difference.groupby(games)
    total, count = grouped.sum(), grouped.size()
    gain = total.sum() / count.sum()
    se = np.sqrt(((total - gain * count) ** 2).sum()) / count.sum()
    print(f"  {name:32s} {gain:.5f}  {se:.5f}")
for label, mask in (("twos", both.value.to_numpy() == 2), ("threes", both.value.to_numpy() == 3)):
    print(f"  {label}: range chances gain {(base - losses['range chances'])[mask].mean():.5f}")
