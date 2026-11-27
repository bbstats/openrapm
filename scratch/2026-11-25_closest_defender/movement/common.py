"""The analysis frame: one row per labeled attempt, joined to the play-by-play, the ten on the floor, heights and
positions.  Built once by `collect()` from the per-game parse output; `frame()` reads it back."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TAB = HERE / "tables"
SHARED = HERE.parent / "shared"
ANCHOR_TYPES = {"Made Shot", "Missed Shot", "Free Throw", "Rebound", "Turnover", "Substitution", "Timeout",
                "Jump Ball", "period"}


def _concat(name):
    fs = sorted((OUT / name).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def floor_extras() -> pd.DataFrame:
    """Per play-by-play row: the anchor clock (last row before it that cannot belong to the shot: shots, free
    throws, rebounds, turnovers, substitutions, timeouts, jump balls, period starts) and the score before it."""
    F = pd.read_parquet(SHARED / "floor_2016_RS.parquet")
    F = F.sort_values(["game_id", "action_id"]).reset_index(drop=True)
    c = F["clock_s"].where(F["action_type"].isin(ANCHOR_TYPES))
    F["anchor_clock"] = c.groupby(F["game_id"]).transform(lambda s: s.shift(1).ffill())
    made_ft = (F.action_type == "Free Throw") & ~F.description.str.startswith("MISS", na=False)
    pts = np.where(F.action_type == "Made Shot", F.shot_value, 0) + np.where(made_ft, 1, 0)
    home = F.team_id == F.home_id
    F["hp"] = np.where(home, pts, 0)
    F["ap"] = np.where(~home & (F.team_id != 0), pts, 0)
    F["h_before"] = F.groupby("game_id")["hp"].cumsum() - F["hp"]
    F["a_before"] = F.groupby("game_id")["ap"].cumsum() - F["ap"]
    return F


def collect():
    TAB.mkdir(exist_ok=True)
    S = _concat("shots")
    P = _concat("pairs")
    R = _concat("roster")
    P.to_parquet(TAB / "pairs.parquet", index=False)
    R.to_parquet(TAB / "roster.parquet", index=False)
    I = pd.read_parquet(HERE / "inputs_2016.parquet")
    X = S.merge(I, on=["game_id", "action_number", "kind"], how="left", validate="one_to_one")
    F = floor_extras()
    keep = ["game_id", "action_number", "anchor_clock", "h_before", "a_before", "home_id", "away_id",
            "h1", "h2", "h3", "h4", "h5", "a1", "a2", "a3", "a4", "a5", "valid", "shot_dist", "action_type"]
    fl = F[keep].copy()
    # a trip's action_number is its foul row; a field-goal attempt's is the shot row
    fl = fl.drop_duplicates(["game_id", "action_number"])
    X = X.merge(fl, on=["game_id", "action_number"], how="left")
    shoot_home = X.team == X.home_id
    X["margin"] = np.where(shoot_home, X.h_before - X.a_before, X.a_before - X.h_before)
    X["poss_start"] = X["clock"] + X["seconds_in"]
    X["secs_anchor"] = np.clip(X["poss_start"] - X["anchor_clock"], 0, None)
    from openrapm.data.bio import player_bio
    from openrapm.data.config import load_config
    b = player_bio(load_config()).set_index("player_id")["height"]
    pos = R.drop_duplicates("player_id").set_index("player_id")["position"]
    X["sh_height"] = X.shooter.map(b)
    X["sh_pos"] = X.shooter.map(pos)
    for k in range(1, 6):
        X[f"h{k}_def"] = X[f"d{k}"].map(b)
    # the floor's five defenders must be the tracking's five
    fd = np.where(shoot_home.to_numpy()[:, None], X[["a1", "a2", "a3", "a4", "a5"]].to_numpy(),
                  X[["h1", "h2", "h3", "h4", "h5"]].to_numpy())
    td = X[["d1", "d2", "d3", "d4", "d5"]].to_numpy()
    X["floor_match"] = [len(set(a) & set(t)) for a, t in zip(fd, td)]
    X["shooter_match"] = X.shooter == X.shooter_mv
    X.to_parquet(TAB / "shots.parquet", index=False)
    print("attempts labeled", len(X), "games", X.game_id.nunique())
    print("shooter id agrees", X.shooter_match.mean(), "five defenders agree with the floor table",
          (X.floor_match == 5).mean())
    return X


def frame(fga_only=True) -> pd.DataFrame:
    X = pd.read_parquet(TAB / "shots.parquet")
    if fga_only:
        X = X[X.kind == "fga"]
    return X


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    collect()
