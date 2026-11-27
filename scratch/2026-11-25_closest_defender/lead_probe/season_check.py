"""The lead's own check of the full-season result, with its own scoring and its own make model.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/season_check.py [2015]

Reads the per-shot chances the `season` agent saved (season/out/<season>_*_per_shot.parquet) and the complete shot
log, and measures from scratch:
  1. how often the most likely distance range is the log's range (the truth-free chances and the log-trained ones);
  2. how often the most likely closest defender is the log's;
  3. the gain in held-out log loss of a make model when the truth-free range chances are added to play-by-play
     inputs, beside the true range and the true distance.  Five groups of games, each scored by a model fitted on the
     other four; the standard error is over games.
The make model here is a plain LightGBM on the shot's location group, how the possession reached it, its value and its
distance (two coarse bands inside 10 ft, because the scorer logs a made close shot nearer the rim).  It is not the
agent's model: the point is whether an independent one sees the same gain.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
season = int(sys.argv[1]) if len(sys.argv) > 1 else 2015

per_shot = pd.read_parquet(next((BASE / "season" / "out").glob(f"{season}_*_per_shot.parquet")))
print("columns saved by the agent:", list(per_shot.columns))
truth = pd.read_parquet(BASE / "shared" / f"shotlog_{season}_full_joined.parquet")
both = truth.merge(per_shot, on=["game_id", "action_number"], how="inner", suffixes=("", "_agent"))
if "has_counts" in both.columns:
    both = both[both.has_counts.astype(bool)]
print(f"logged attempts with counts: {len(both)} in {both.game_id.nunique()} games")

edges = [-np.inf, 2, 4, 6, np.inf]
true_range = np.digitize(both.def_dist.to_numpy(), edges[1:-1])          # 0..3
for label in ("free", "log"):
    columns = [f"{label}_b0_2", f"{label}_b2_4", f"{label}_b4_6", f"{label}_b6p"]
    chances = both[columns].to_numpy()
    print(f"{label}: columns {columns}; most likely range is the log's: "
          f"{(chances.argmax(axis=1) == true_range).mean():.4f}; mean chance of the log's range: "
          f"{chances[np.arange(len(both)), true_range].mean():.4f}")

defender_ids = both[["d1", "d2", "d3", "d4", "d5"]].to_numpy()
defender_chances = both[["def_p1", "def_p2", "def_p3", "def_p4", "def_p5"]].to_numpy()
picked = defender_ids[np.arange(len(both)), defender_chances.argmax(axis=1)]
print(f"most likely defender is the log's closest defender: {(picked == both.def_id.to_numpy()).mean():.4f}")

# ---- the make model
# Two things the range chances could smuggle in that are not tracking: how many shots the shooter took that quarter
# (a quarter's counts are sharper when he took few; volume follows makes) and who the shooter is.  Both go into the
# play-by-play side here, so a gain from the chances has to come from the ranges themselves.
quarter = np.minimum(both.period.to_numpy(), 5)
volume = both.assign(quarter=quarter).groupby(["game_id", "shooter", "quarter", "value"]).made.transform("size")
frame = pd.DataFrame({
    "spot": both.spot.astype("category").cat.codes.to_numpy(),
    "context": both.context.astype("category").cat.codes.to_numpy(),
    "value": both.value.to_numpy(),
    "distance": np.where(both.shot_dist < 6, 3.0, np.where(both.shot_dist < 10, 8.0, both.shot_dist)),
    "attempts_this_quarter": volume.to_numpy(),
    "shooter": both.shooter.astype("category").cat.codes.to_numpy(),
})
free_columns = ["free_b0_2", "free_b2_4", "free_b4_6", "free_b6p"]
extras = {
    "play-by-play only": pd.DataFrame(index=frame.index),
    "truth-free range chances": both[free_columns].reset_index(drop=True),
    "true range": pd.get_dummies(pd.Series(true_range), prefix="range").astype(float),
    "true distance": pd.DataFrame({"def_dist": both.def_dist.to_numpy()}),
}
frame = frame.reset_index(drop=True)
made = both.made.to_numpy()
games = both.game_id.to_numpy()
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
    print(f"{name:28s} held-out log loss {loss.mean():.5f}")

base = losses["play-by-play only"]
true_gain = (base - losses["true distance"]).mean()
print("\ngain over play-by-play only, a shot; standard error over games; share of the true distance's gain")
for name in ("truth-free range chances", "true range", "true distance"):
    difference = pd.Series(base - losses[name])
    by_game = difference.groupby(games)
    per_game_sum, per_game_n = by_game.sum(), by_game.size()
    gain = per_game_sum.sum() / per_game_n.sum()
    se = np.sqrt(((per_game_sum - gain * per_game_n) ** 2).sum()) / per_game_n.sum()
    print(f"  {name:28s} {gain:.5f}  {se:.5f}  {gain / true_gain:.2f}")
for label, mask in (("twos", both.value.to_numpy() == 2), ("threes", both.value.to_numpy() == 3)):
    print(f"  {label}: truth-free gain {(base - losses['truth-free range chances'])[mask].mean():.5f}, "
          f"true distance {(base - losses['true distance'])[mask].mean():.5f}")
