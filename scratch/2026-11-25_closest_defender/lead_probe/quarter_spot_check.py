"""The lead's own check of the per-quarter counts, from the raw saved answers and the matched shot log.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/quarter_spot_check.py

For the ten dates the `pinning` agent pulled per quarter:
  1. is Period honored: a shooter's served attempts in a quarter, summed over the four bands, against his field-goal
     attempts in that quarter in the play-by-play;
  2. where a shooter took exactly one two or exactly one three in a quarter, the served counts name that shot's band
     outright: how often is that band the shot log's band (the log's distance cut at 2, 4 and 6 ft)?
  3. how many shots are named outright this way, per quarter against per game.
Nothing is asked of stats.nba.com.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
ANSWERS = ROOT / "data" / "tracking" / "pinning_counts" / "2015"
SHARED = ROOT / "scratch" / "2026-11-25_closest_defender" / "shared"
BANDS = ["b0_2", "b2_4", "b4_6", "b6p"]


def served(date_dir: Path, band: str, quarter: int | None) -> pd.DataFrame:
    """One saved answer as a table of player id, twos attempted, threes attempted."""
    name = f"shot__{band}" + (f"_q{quarter}" if quarter else "") + ".json"
    saved = json.loads((date_dir / name).read_text(encoding="utf-8"))
    answer = json.loads(saved["text"])            # the agent saved the site's raw text beside the request
    result = answer["resultSets"][0]
    table = pd.DataFrame(result["rowSet"], columns=result["headers"])
    return table[["PLAYER_ID", "FG2A", "FG3A"]].assign(band=band, quarter=quarter or 0)


def main() -> None:
    log = pd.read_parquet(SHARED / "shotlog_2015_joined.parquet")
    floor = pd.read_parquet(SHARED / "floor_2015_RS.parquet",
                            columns=["game_id", "action_type", "period", "person_id", "shot_value"])
    gamelog = pd.read_parquet(sorted((ROOT / "data" / "raw" / "gamelog").glob("2015_RS*"))[0])
    date_column = next(c for c in gamelog.columns if c.upper() == "GAME_DATE")
    id_column = next(c for c in gamelog.columns if c.upper() == "GAME_ID")
    game_date = dict(zip(gamelog[id_column].astype(str).str.zfill(10), pd.to_datetime(gamelog[date_column]).dt.date.astype(str)))

    dates = sorted(d.name for d in ANSWERS.iterdir() if (d / "shot__b0_2_q1.json").exists())
    print("dates with per-quarter answers:", len(dates), dates)

    attempts = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    attempts["date"] = attempts.game_id.map(game_date)
    log["date"] = log.game_id.map(game_date)
    log["band"] = np.select([log.def_dist < 2, log.def_dist < 4, log.def_dist < 6], BANDS[:3], BANDS[3])

    period_rows, forced_rows = [], []
    for date in dates:
        parts = [served(ANSWERS / date, band, quarter) for band in BANDS for quarter in (1, 2, 3, 4)]
        quarter_counts = pd.concat(parts, ignore_index=True)
        game_counts = pd.concat([served(ANSWERS / date, band, None) for band in BANDS], ignore_index=True)

        # 1. Period honored: served attempts by shooter and quarter against the play-by-play's
        served_total = quarter_counts.assign(fga=quarter_counts.FG2A + quarter_counts.FG3A).groupby(
            ["PLAYER_ID", "quarter"]).fga.sum()
        played = attempts[(attempts.date == date) & (attempts.period <= 4)].groupby(["person_id", "period"]).size()
        played.index.names = ["PLAYER_ID", "quarter"]
        both = pd.concat([served_total.rename("served"), played.rename("pbp")], axis=1).fillna(0)
        period_rows.append(dict(date=date, shooter_quarters=len(both), equal=(both.served == both.pbp).mean(),
                                served=both.served.sum(), pbp=both.pbp.sum()))

        # 2 and 3. shots named outright: one two, or one three, by that shooter in the quarter (or in the game)
        day = log[(log.date == date) & (log.period <= 4)]
        for grain, counts, keys in (("quarter", quarter_counts, ["shooter", "period", "value"]),
                                    ("game", game_counts, ["shooter", "value"])):
            long = counts.melt(id_vars=["PLAYER_ID", "band", "quarter"], value_vars=["FG2A", "FG3A"],
                               var_name="kind", value_name="n")
            long["value"] = np.where(long.kind == "FG2A", 2, 3)
            long = long[long.n > 0]
            cell_keys = ["PLAYER_ID", "quarter", "value"] if grain == "quarter" else ["PLAYER_ID", "value"]
            cell_total = long.groupby(cell_keys).n.sum()
            single = cell_total[cell_total == 1].index
            named = long.set_index(cell_keys).loc[single].reset_index()[cell_keys + ["band"]]
            named = named.rename(columns={"PLAYER_ID": "shooter", "quarter": "period", "band": "served_band"})
            if grain == "game":
                named = named.drop(columns=[c for c in ("period",) if c in named.columns])
            merged = day.merge(named, on=keys, how="inner")
            # keep only shooters' cells where the log also holds exactly one shot (the log misses some shooters)
            merged = merged[merged.groupby(keys).band.transform("size") == 1]
            forced_rows.append(dict(date=date, grain=grain, logged_shots=len(day), named_outright=len(merged),
                                    served_equals_log=(merged.served_band == merged.band).sum()))

    periods = pd.DataFrame(period_rows)
    print("\n1. Is Period honored?  Served attempts by shooter and quarter against the play-by-play")
    print(periods.round(4).to_string(index=False))
    print(f"   all dates: {(periods.equal * periods.shooter_quarters).sum() / periods.shooter_quarters.sum():.4f} of "
          f"shooter-quarters equal; served {periods.served.sum():.0f}, play-by-play {periods.pbp.sum():.0f}")

    forced = pd.DataFrame(forced_rows).groupby("grain")[["logged_shots", "named_outright", "served_equals_log"]].sum()
    forced["share_named_outright"] = forced.named_outright / forced.logged_shots
    forced["served_band_is_log_band"] = forced.served_equals_log / forced.named_outright
    print("\n2 and 3. Shots named outright because the shooter took one two or one three in the cell")
    print(forced.round(4).to_string())


if __name__ == "__main__":
    main()
