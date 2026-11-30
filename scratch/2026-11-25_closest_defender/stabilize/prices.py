"""Step 1 of "Do the looks make shot stats settle faster?": every attempt's expected make under each set of looks.

    OMP_NUM_THREADS=3 .venv/Scripts/python scratch/2026-11-25_closest_defender/stabilize/prices.py [season ...]

The read registered in notes/DECISIONS.md on 2026-11-30.  One row per field-goal attempt of eight regular seasons.
Each price is the chance the shot goes in from a LightGBM model fitted on the other four fifths of that season's games
(five folds, held out by game).  No price knows the shooter, his team or his volume.

    loc           the location: group (inside 10 ft, the rim and paint spots together because the 4 ft line between
                  them sits inside the 0-6 ft band and scorers log makes about 1 ft nearer; midrange; long two;
                  corner three; above-the-break three), distance coarse inside 10 ft (0-6 -> 3, 6-10 -> 8) and in feet
                  beyond, |x| and y in feet beyond 10 ft
    rng           loc + the four defender-distance range chances (no-range mass dropped, the four renormalized)
    full          rng + the five dribble-range and three touch-range chances (no-range mass dropped, renormalized)
  checks, not in the rule:
    rng_prior     loc + the range chances' own play-by-play prior (what the range model knew before the counts:
                  location, the 4 ft rim line, how the possession reached the shot, clock, margin, period)
    rng_placebo   loc + range chances placed from another date's counts for a shooter with the same attempts
    full_prior    loc + the prior chances of all three fields

Writes out/prices_<season>.parquet, one season at a time, skipping a season already written.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SEASON = BASE / "season"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
TAGS = {2014: "2014_163d", 2015: "2015_162d", 2016: "2016_161d", 2017: "2017_162d", 2019: "2019_168d",
        2024: "2024_160d", 2025: "2025_163d", 2026: "2026_164d"}
RANGES = ["b0_2", "b2_4", "b4_6", "b6p"]
GROUP = {"rim": 0, "paint": 0, "mid": 1, "long_two": 2, "corner_three": 3, "above_break_three": 4}


def say(msg):
    print(f"{time.strftime('%I:%M:%S %p')}  {msg}", flush=True)


def norm(M: np.ndarray) -> np.ndarray:
    """Drop the last column (no range) and renormalize the rest to add to 1; a row with nothing left gets equal
    chances."""
    M = np.asarray(M, float)[:, :-1]
    s = M.sum(1, keepdims=True)
    return np.where(s > 1e-9, M / np.clip(s, 1e-12, None), 1.0 / M.shape[1])


def load(season: int) -> pd.DataFrame:
    tag = TAGS[season]
    n = tag.split("_")[1][:-1]
    per = pd.read_parquet(SEASON / "out" / f"{tag}_per_shot.parquet")
    cache = SEASON / "cache"
    shots = pd.read_parquet(cache / f"shots_{season}.parquet",
                            columns=["game_id", "action_number", "team", "dist_c", "ax_c", "y_c", "context",
                                     "o1", "o2", "o3", "o4", "o5"])
    df = per[["game_id", "action_number", "date", "shooter", "value", "made", "spot", "d1", "d2", "d3", "d4", "d5",
              "has_counts"]].merge(shots, on=["game_id", "action_number"], how="left", validate="one_to_one")
    assert len(df) == len(per) and df.team.notna().all(), season
    floor = pd.read_parquet(BASE / "shared" / f"floor_{season}_RS.parquet", columns=["game_id", "home_id", "away_id"])
    teams = floor.drop_duplicates("game_id")
    df = df.merge(teams, on="game_id", how="left")
    df["opp"] = np.where(df.team == df.home_id, df.away_id, df.home_id)
    assert ((df.team == df.home_id) | (df.team == df.away_id)).mean() > 0.999, season
    df["grp"] = df.spot.map(GROUP).fillna(0).astype(int)
    df["three"] = (df.value == 3).astype(int)

    looks = {}
    looks["rng"] = norm(per[[f"free_{b}" for b in RANGES] + ["free_none"]].to_numpy())
    looks["rng_prior"] = norm(per[[f"free_prior_{b}" for b in RANGES] + ["free_prior_none"]].to_numpy())
    looks["rng_placebo"] = norm(pd.read_parquet(cache / f"{tag}_em_Q_placebo_dates.parquet").to_numpy())
    for field in ("dribble", "touch"):
        looks[f"{field}"] = norm(pd.read_parquet(cache / f"{tag}_f{n}_{field}_Q.parquet").to_numpy())
        looks[f"{field}_prior"] = norm(pd.read_parquet(cache / f"{tag}_f{n}_{field}_P.parquet").to_numpy())
    for k, M in looks.items():
        assert len(M) == len(df), (season, k)
    return df, looks


def main():
    seasons = [int(a) for a in sys.argv[1:]] or list(TAGS)
    for season in seasons:
        path = OUT / f"prices_{season}.parquet"
        if path.exists():
            say(f"{season}: already written")
            continue
        t0 = time.time()
        df, looks = load(season)
        loc = df[["grp", "dist_c", "ax_c", "y_c", "three"]].to_numpy(float)
        sets = {
            "loc": loc,
            "rng": np.column_stack([loc, looks["rng"]]),
            "full": np.column_stack([loc, looks["rng"], looks["dribble"], looks["touch"]]),
            "rng_prior": np.column_stack([loc, looks["rng_prior"]]),
            "rng_placebo": np.column_stack([loc, looks["rng_placebo"]]),
            "full_prior": np.column_stack([loc, looks["rng_prior"], looks["dribble_prior"], looks["touch_prior"]]),
        }
        made = df.made.to_numpy()
        folds = list(GroupKFold(n_splits=5).split(loc, made, df.game_id.to_numpy()))
        out = df.drop(columns=["home_id", "away_id", "has_counts"]).copy()
        out["has_counts"] = df.has_counts.astype(bool)
        for name, X in sets.items():
            p = np.zeros(len(X))
            for fit_rows, score_rows in folds:
                model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=3,
                                           verbose=-1)
                model.fit(X[fit_rows], made[fit_rows], categorical_feature=[0])
                p[score_rows] = model.predict_proba(X[score_rows])[:, 1]
            p = np.clip(p, 1e-6, 1 - 1e-6)
            out[f"p_{name}"] = p
            ll = -(made * np.log(p) + (1 - made) * np.log(1 - p))
            say(f"{season} {name:12s} held-out log loss {ll.mean():.5f} (twos {ll[df.value == 2].mean():.5f}, "
                f"threes {ll[df.value == 3].mean():.5f}); mean price {p.mean():.4f}, made {made.mean():.4f}")
        out.to_parquet(path, index=False)
        say(f"{season}: {len(out)} attempts written [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
