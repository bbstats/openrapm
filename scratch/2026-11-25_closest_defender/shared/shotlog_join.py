"""The 2014-15 shot log matched to the play-by-play: one row per logged attempt with the true closest defender, his
distance, and the five defenders on the floor.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shared/shotlog_join.py

reads   data/tracking/shotlog_openml/dataset_42806.pq (OpenML 42806, a mirror of Kaggle's dansbecker/nba-shot-logs)
        scratch/2026-11-25_closest_defender/shared/floor_2015_RS.parquet
        the pipeline's per-shot table (openrapm.data.creation_counts.season_shots)
writes  scratch/2026-11-25_closest_defender/shared/shotlog_2015_joined.parquet

The log has no play-by-play event number and its game clock runs about 2 s ahead of the play-by-play's, so it is matched
by ORDER: within a game, a shooter's n-th attempt in the log is his n-th field-goal attempt in the play-by-play
(period, then clock, then action number), kept only where the period, the shot value and the result all agree.  This
is the rule of the October research (tag archive/research-2026-10, src/eracoef/tracking.py), which matched 99.6%.

Columns written:
    game_id, action_number, period, clock_s, shooter, shooter_team, made, value, x, y, shot_dist      play-by-play
    spot, context, assisted, and_one                                                             the pipeline's table
    def_id, def_dist, log_dist, shot_clock, dribbles, touch_time, log_clock, log_order           the shot log (truth)
    o1..o5, d1..d5        the shooter's five and the defending five on the floor at the shot (sorted ids)
    valid                 both fives known
    def_on_floor          the log's closest defender is one of d1..d5
    blocker_id            the blocker when the shot was blocked, else 0                 (known after the result)
    fouler_id             the shooting fouler on a made shot with a foul on the play, else 0  (known after the result)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.data.config import load_config
from openrapm.data.creation_counts import season_shots

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
HOME = ["h1", "h2", "h3", "h4", "h5"]
AWAY = ["a1", "a2", "a3", "a4", "a5"]


def game_clock(text) -> float:
    minutes, _, seconds = str(text).partition(":")
    try:
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return np.nan


def load_log() -> pd.DataFrame:
    raw = pd.read_parquet(ROOT / "data" / "tracking" / "shotlog_openml" / "dataset_42806.pq")
    print("shot log columns:", list(raw.columns))
    log = pd.DataFrame({
        "game_id": "00" + raw["GAME_ID"].astype("int64").astype(str).str.zfill(8),
        "shooter": raw["player_id"].astype("int64"),
        "log_period": raw["PERIOD"].astype(int),
        "log_order": raw["SHOT_NUMBER"].astype(int),
        "log_value": raw["PTS_TYPE"].astype(int),
        "log_made": raw["FGM"].astype(int),
        "log_clock": raw["GAME_CLOCK"].astype(str).map(game_clock),
        "shot_clock": pd.to_numeric(raw["SHOT_CLOCK"], errors="coerce"),
        "dribbles": pd.to_numeric(raw["DRIBBLES"], errors="coerce"),
        "touch_time": pd.to_numeric(raw["TOUCH_TIME"], errors="coerce"),
        "log_dist": pd.to_numeric(raw["SHOT_DIST"], errors="coerce"),
        "def_dist": pd.to_numeric(raw["CLOSE_DEF_DIST"], errors="coerce"),
        "def_id": pd.to_numeric(raw["CLOSEST_DEFENDER_PLAYER_ID"], errors="coerce").fillna(0).astype("int64"),
    })
    return log


def main() -> None:
    log = load_log()
    floor = pd.read_parquet(HERE / "floor_2015_RS.parquet")
    floor["row"] = np.arange(len(floor))
    attempts = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    attempts = attempts.sort_values(["game_id", "period", "clock_s", "action_number"],
                                    ascending=[True, True, False, True])
    attempts["log_order"] = attempts.groupby(["game_id", "person_id"]).cumcount() + 1
    attempts["made"] = (attempts.action_type == "Made Shot").astype(int)
    attempts = attempts.rename(columns={"person_id": "shooter", "team_id": "shooter_team", "shot_value": "value"})

    joined = log.merge(attempts, on=["game_id", "shooter", "log_order"], how="left", indicator=True)
    found = joined["_merge"] == "both"
    agree = found & (joined.log_period == joined.period) & (joined.log_value == joined.value) \
        & (joined.log_made == joined.made)
    print(f"log rows {len(log)}; in games on disk and matched by order {found.sum()}; "
          f"period, value and result all agree {agree.sum()} ({agree.mean():.4f})")
    joined = joined[agree].drop(columns=["_merge", "log_period", "log_value", "log_made"]).copy()

    is_home = (joined.shooter_team == joined.home_id).to_numpy()
    home, away = joined[HOME].to_numpy(), joined[AWAY].to_numpy()
    offense = np.where(is_home[:, None], home, away)
    defense = np.where(is_home[:, None], away, home)
    for slot in range(5):
        joined[f"o{slot + 1}"] = offense[:, slot]
        joined[f"d{slot + 1}"] = defense[:, slot]
    joined["def_on_floor"] = (defense == joined.def_id.to_numpy()[:, None]).any(axis=1)

    blocks = floor[(floor.action_type == "") & floor.description.str.contains("BLOCK")]
    blocks = blocks.drop_duplicates(["game_id", "action_number"]).set_index(["game_id", "action_number"]).person_id
    keys = pd.MultiIndex.from_frame(joined[["game_id", "action_number"]])
    joined["blocker_id"] = blocks.reindex(keys).fillna(0).astype("int64").to_numpy()

    # the shooting fouler on a made shot: a shooting foul by the defending team at the same clock, in the next 12 rows
    action = floor.action_type.to_numpy()
    sub = floor.sub_type.to_numpy()
    team = floor.team_id.to_numpy()
    person = floor.person_id.to_numpy()
    clock = floor.clock_s.to_numpy()
    period = floor.period.to_numpy()
    game = floor.game_id.to_numpy()
    fouler = np.zeros(len(joined), dtype="int64")
    rows = joined.row.to_numpy().astype(int)
    shooter_team = joined.shooter_team.to_numpy()
    made = joined.made.to_numpy()
    for position, row in enumerate(rows):
        if not made[position]:
            continue
        for later in range(row + 1, min(row + 13, len(floor))):
            if game[later] != game[row] or period[later] != period[row] or clock[later] != clock[row]:
                break
            if action[later] in ("Made Shot", "Missed Shot", "Turnover"):
                break
            if action[later] == "Foul" and "Shooting" in sub[later] and team[later] != shooter_team[position]:
                fouler[position] = person[later]
                break
    joined["fouler_id"] = fouler

    shots, _ = season_shots(2015, load_config())
    extra = shots[["game_id", "action_number", "spot", "context", "assisted", "and_one"]]
    joined = joined.merge(extra, on=["game_id", "action_number"], how="left")

    keep = ["game_id", "action_number", "period", "clock_s", "shooter", "shooter_team", "made", "value", "x", "y",
            "shot_dist", "spot", "context", "assisted", "and_one", "def_id", "def_dist", "log_dist", "shot_clock",
            "dribbles", "touch_time", "log_clock", "log_order", "o1", "o2", "o3", "o4", "o5", "d1", "d2", "d3", "d4",
            "d5", "valid", "def_on_floor", "blocker_id", "fouler_id"]
    joined = joined[keep].reset_index(drop=True)
    joined.to_parquet(HERE / "shotlog_2015_joined.parquet", index=False)

    ok = joined[joined.valid]
    print(f"written {len(joined)} rows, {joined.game_id.nunique()} games, {joined.shooter.nunique()} shooters, "
          f"{joined.def_id.nunique()} defenders")
    print(f"spot or context missing: {joined.spot.isna().sum()}")
    print(f"both fives known: {joined.valid.mean():.4f}; the log's closest defender is on the floor: "
          f"{ok.def_on_floor.mean():.4f}")
    blocked = ok[ok.blocker_id > 0]
    print(f"blocked shots {len(blocked)}; the blocker is the log's closest defender: "
          f"{(blocked.blocker_id == blocked.def_id).mean():.4f}; median distance {blocked.def_dist.median():.1f} ft")
    fouled = ok[ok.fouler_id > 0]
    print(f"made shots with a shooting foul {len(fouled)} (pipeline and_one among them "
          f"{fouled.and_one.mean():.3f}); the fouler is the log's closest defender: "
          f"{(fouled.fouler_id == fouled.def_id).mean():.4f}; median distance {fouled.def_dist.median():.1f} ft")
    print(f"all shots: median distance {ok.def_dist.median():.1f} ft; "
          f"share within 2 ft {(ok.def_dist < 2).mean():.3f}; 2-4 {((ok.def_dist >= 2) & (ok.def_dist < 4)).mean():.3f}; "
          f"4-6 {((ok.def_dist >= 4) & (ok.def_dist < 6)).mean():.3f}; 6+ {(ok.def_dist >= 6).mean():.3f}")
    print(ok.groupby("spot").agg(shots=("made", "size"), make=("made", "mean"), median_dist=("def_dist", "median"),
                                 blocked=("blocker_id", lambda s: (s > 0).mean())).round(3).to_string())


if __name__ == "__main__":
    main()
