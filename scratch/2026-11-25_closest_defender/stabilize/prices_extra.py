"""A check added after the first result: the dribble and touch placebo price, appended to out/prices_<season>.parquet.

    OMP_NUM_THREADS=3 .venv/Scripts/python scratch/2026-11-25_closest_defender/stabilize/prices_extra.py

    full_dtplacebo   loc + the range chances + dribble and touch chances placed from another date's shooter-game with
                     the same numbers of twos and threes (fields.py's "_same" files: someone else's counts, no volume
                     of this game's)

If estimate 4's gain over estimate 3 is this shooter's own dribbles and touch time, this price loses it.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from prices import OUT, SEASON, TAGS, load, norm, say  # noqa: E402


def main():
    for season, tag in TAGS.items():
        path = OUT / f"prices_{season}.parquet"
        out = pd.read_parquet(path)
        if "p_full_dtplacebo" in out:
            say(f"{season}: already there")
            continue
        df, looks = load(season)
        assert (df.game_id.to_numpy() == out.game_id.to_numpy()).all()
        n = tag.split("_")[1][:-1]
        same = {f: norm(pd.read_parquet(SEASON / "cache" / f"{tag}_f{n}_{f}_Q_same.parquet").to_numpy())
                for f in ("dribble", "touch")}
        loc = df[["grp", "dist_c", "ax_c", "y_c", "three"]].to_numpy(float)
        X = np.column_stack([loc, looks["rng"], same["dribble"], same["touch"]])
        made = df.made.to_numpy()
        p = np.zeros(len(X))
        for fit_rows, score_rows in GroupKFold(n_splits=5).split(X, made, df.game_id.to_numpy()):
            model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=3, verbose=-1)
            model.fit(X[fit_rows], made[fit_rows], categorical_feature=[0])
            p[score_rows] = model.predict_proba(X[score_rows])[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = -(made * np.log(p) + (1 - made) * np.log(1 - p))
        say(f"{season} full_dtplacebo held-out log loss {ll.mean():.5f} (twos {ll[df.value == 2].mean():.5f}, "
            f"threes {ll[df.value == 3].mean():.5f})")
        out["p_full_dtplacebo"] = p
        out.to_parquet(path, index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
