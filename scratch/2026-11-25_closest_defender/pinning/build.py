"""Every field-goal attempt of 2014-15 with its defenders, location, truth where the log has it, and the served
per-date counts in long form.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/build.py

writes (in this folder)
    shots_2015.parquet    every FGA of the regular season on disk: game_id, date, action_number, period, clock_s,
                          shooter, team, value, made, x, y, shot_dist, spot, context, d1..d5 (the defending five),
                          blocker_id, fouler_id (known after the result), and from the log: def_id, def_dist,
                          log_dist (tracking's shot distance), in_log
    served_shooter.parquet  date, player, kind (b0_2, b2_4, b4_6, b6p, all), FG2A, FG2M, FG3A, FG3M
    served_defender.parquet date, player, cat (overall, three, two, lt6, lt10, gt15), dfga, dfgm
    bio.parquet           player, height, weight, position (the season defense dashboard's G / F / C)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ask import RAW, load, table  # noqa: E402

HOME = ["h1", "h2", "h3", "h4", "h5"]
AWAY = ["a1", "a2", "a3", "a4", "a5"]
DEF_COLS = {"overall": ("D_FGA", "D_FGM"), "three": ("FG3A", "FG3M"), "two": ("FG2A", "FG2M"),
            "lt6": ("FGA_LT_06", "FGM_LT_06"), "lt10": ("FGA_LT_10", "FGM_LT_10"), "gt15": ("FGA_GT_15", "FGM_GT_15")}


def shots_table(season: int = 2015) -> pd.DataFrame:
    from openrapm.data.config import load_config
    from openrapm.data.creation_counts import season_shots
    from openrapm.data.ingest import load_gamelog
    cfg = load_config()
    floor = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet")
    floor["row"] = np.arange(len(floor))
    att = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    att["made"] = (att.action_type == "Made Shot").astype(int)
    att = att.rename(columns={"person_id": "shooter", "team_id": "team", "shot_value": "value"})
    is_home = (att.team == att.home_id).to_numpy()
    home, away = att[HOME].to_numpy(), att[AWAY].to_numpy()
    defense = np.sort(np.where(is_home[:, None], away, home), axis=1)
    offense = np.sort(np.where(is_home[:, None], home, away), axis=1)
    for k in range(5):
        att[f"d{k + 1}"] = defense[:, k]
        att[f"o{k + 1}"] = offense[:, k]

    blocks = floor[(floor.action_type == "") & floor.description.str.contains("BLOCK", na=False)]
    blocks = blocks.drop_duplicates(["game_id", "action_number"]).set_index(["game_id", "action_number"]).person_id
    keys = pd.MultiIndex.from_frame(att[["game_id", "action_number"]])
    att["blocker_id"] = blocks.reindex(keys).fillna(0).astype("int64").to_numpy()

    # shooting fouler on a made shot (a fouled miss is not a field-goal attempt): the shared join's rule
    action, sub = floor.action_type.to_numpy(), floor.sub_type.astype(str).to_numpy()
    team, person = floor.team_id.to_numpy(), floor.person_id.to_numpy()
    clock, period, game = floor.clock_s.to_numpy(), floor.period.to_numpy(), floor.game_id.to_numpy()
    fouler = np.zeros(len(att), dtype="int64")
    for pos, (row, mk, tm) in enumerate(zip(att.row.to_numpy(), att.made.to_numpy(), att.team.to_numpy())):
        if not mk:
            continue
        for later in range(row + 1, min(row + 13, len(floor))):
            if game[later] != game[row] or period[later] != period[row] or clock[later] != clock[row]:
                break
            if action[later] in ("Made Shot", "Missed Shot", "Turnover"):
                break
            if action[later] == "Foul" and "Shooting" in sub[later] and team[later] != tm:
                fouler[pos] = person[later]
                break
    att["fouler_id"] = fouler

    shots, _ = season_shots(season, cfg)
    att = att.merge(shots[["game_id", "action_number", "spot", "context", "assisted"]],
                    on=["game_id", "action_number"], how="left")
    gl = load_gamelog(season, "RS", cfg)[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    att = att.merge(gl.rename(columns={"GAME_ID": "game_id", "GAME_DATE": "date"}), on="game_id", how="left")

    log = pd.read_parquet(SHARED / "shotlog_2015_joined.parquet",
                          columns=["game_id", "action_number", "def_id", "def_dist", "log_dist", "shot_clock",
                                   "dribbles", "touch_time"])
    att = att.merge(log, on=["game_id", "action_number"], how="left")
    att["in_log"] = att.def_id.notna()
    keep = ["game_id", "date", "action_number", "period", "clock_s", "shooter", "team", "value", "made", "x", "y",
            "shot_dist", "spot", "context", "assisted", "valid", "d1", "d2", "d3", "d4", "d5", "o1", "o2", "o3", "o4",
            "o5", "blocker_id",
            "fouler_id", "def_id", "def_dist", "log_dist", "shot_clock", "dribbles", "touch_time", "in_log"]
    att = att[keep].reset_index(drop=True)
    for c in ["shooter", "team", "value", "d1", "d2", "d3", "d4", "d5", "o1", "o2", "o3", "o4", "o5"]:
        att[c] = att[c].fillna(0).astype("int64")
    return att


def served(season: int):
    base = RAW / str(season)
    srows, drows = [], []
    if not base.exists():
        return pd.DataFrame(), pd.DataFrame()
    for ddir in sorted(base.iterdir()):
        date = ddir.name
        for f in sorted(ddir.glob("*.json")):
            name = f"{season}/{date}/{f.stem}"
            fam, kind = f.stem.split("__")
            t = table(load(name))
            if t is None or t.empty:
                continue
            if fam == "inside":                       # the bands of shots under 10 ft (tracking's distance)
                fam, kind = "shot", "in_" + kind
            if fam == "shot":
                t = t.rename(columns={"PLAYER_ID": "player"})
                t = t[["player", "FG2A", "FG2M", "FG3A", "FG3M", "FGA", "FGM"]].assign(date=date, kind=kind)
                srows.append(t)
            else:
                a, m = DEF_COLS[kind.split("_q")[0]]
                t = pd.DataFrame({"player": t.CLOSE_DEF_PERSON_ID, "dfga": t[a], "dfgm": t[m],
                                  "position": t.PLAYER_POSITION, "team": t.PLAYER_LAST_TEAM_ID})
                drows.append(t.assign(date=date, cat=kind))
    return pd.concat(srows, ignore_index=True), pd.concat(drows, ignore_index=True)


def bio_table() -> pd.DataFrame:
    from openrapm.data.bio import player_bio
    from openrapm.data.config import load_config
    b = player_bio(load_config())[["player_id", "height", "weight"]].rename(columns={"player_id": "player"})
    pos = pd.read_parquet(HERE.parents[2] / "data" / "raw" / "dashboards" / "tracking" / "defend_overall" /
                          "2015_RS.parquet")[["CLOSE_DEF_PERSON_ID", "PLAYER_POSITION"]]
    pos = pos.rename(columns={"CLOSE_DEF_PERSON_ID": "player", "PLAYER_POSITION": "position"})
    b = b.merge(pos.drop_duplicates("player"), on="player", how="outer")
    b["player"] = b.player.astype("int64")
    return b


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "shots"):
        s = shots_table(2015)
        s.to_parquet(HERE / "shots_2015.parquet", index=False)
        print(f"shots {len(s)}, in log {s.in_log.sum()}, spot missing {s.spot.isna().sum()}, "
              f"date missing {s.date.isna().sum()}")
        bio_table().to_parquet(HERE / "bio.parquet", index=False)
    if which in ("all", "served"):
        for season in (2015, 2027):
            sh, de = served(season)
            if len(sh):
                sh.to_parquet(HERE / f"served_shooter_{season}.parquet", index=False)
                de.to_parquet(HERE / f"served_defender_{season}.parquet", index=False)
                print(season, "served shooter rows", len(sh), "dates", sh.date.nunique(),
                      "defender rows", len(de))


if __name__ == "__main__":
    main()
