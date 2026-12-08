"""Read 3's description: is the game different in the playoffs, and late in a close game, in the ways the wing-defense
claim says ("the game slows down, more ISOs")?  Every season 1997-2026, from the shot table of the play-by-play
(data/event_counts/<season>_creation_shots.parquet), the play-by-play's running score and the stints.

Settings
    playoffs         a playoff game, against the regular season
    late and close   a shot in the last five minutes of the fourth quarter or in overtime with the score within 5
                     before it, against every other shot of the same phase

Measures, per season and setting
    assisted_share         assisted makes / made field goals
    seconds_to_first_shot  mean seconds into the possession at its first shot
    transition_share       first shots the shot table calls transition / first shots
    late_clock_share       first shots 20 or more seconds into the possession / first shots
    top_option_share       of his team's field-goal attempts while he is on the floor, the share its top option took;
                           the top option is the team's leader in field-goal attempts per game in the regular season
    pace                   possessions per 48 minutes (regular season against playoffs only)

    .venv/Scripts/python scratch/2026-12-08_wing_defense/10_settings_describe.py

Writes outputs/wing_defense/settings_by_season.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402
from openrapm.data.ingest import game_table, load_gamelog, played_phases  # noqa: E402

ERAS = (("all seasons", 1997, 2026), ("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
SLOTS_H, SLOTS_A = [f"h{k}" for k in range(1, 6)], [f"a{k}" for k in range(1, 6)]


def scores(season: int) -> pd.DataFrame:
    """game_id, action_number, margin_before: the absolute score margin before each action."""
    frames = []
    for path in sorted((wd.ROOT / f"data/raw/pbp/{season}").glob("*.parquet")):
        d = pd.read_parquet(path, columns=["gameId", "actionNumber", "scoreHome", "scoreAway"])
        home = pd.to_numeric(d.scoreHome, errors="coerce").ffill().fillna(0.0)
        away = pd.to_numeric(d.scoreAway, errors="coerce").ffill().fillna(0.0)
        margin = (home - away).abs().shift(1).fillna(0.0)
        frames.append(pd.DataFrame({"game_id": d.gameId.astype(str), "action_number": d.actionNumber.to_numpy(),
                                    "margin_before": margin.to_numpy()}).drop_duplicates(["game_id", "action_number"]))
    return pd.concat(frames, ignore_index=True)


def season_rows(season: int, cfg: dict) -> list:
    shots = pd.read_parquet(wd.ROOT / f"data/event_counts/{season}_creation_shots.parquet",
                            columns=["game_id", "phase", "action_number", "period", "clock", "team", "shooter", "made",
                                     "assisted", "seconds_in", "attempt", "context"])
    shots["game_id"] = shots.game_id.astype(str)
    shots = shots.merge(scores(season), on=["game_id", "action_number"], how="left")
    shots["late"] = (shots.period >= 4) & (shots.clock <= 300) & (shots.margin_before <= 5)
    phases = played_phases(season, cfg)
    games = pd.concat([game_table(load_gamelog(season, phase, cfg)) for phase in phases], ignore_index=True)
    games["game_id"] = games.game_id.astype(str)
    stints = pd.concat([pd.read_parquet(wd.ROOT / f"data/stints/{season}_{phase}.parquet",
                                        columns=["game_id", "period", "start_clock", "poss_h", "poss_a", *SLOTS_H,
                                                 *SLOTS_A]).assign(phase=phase) for phase in phases],
                       ignore_index=True)
    stints["game_id"] = stints.game_id.astype(str)

    # the team's top option: its leader in field-goal attempts per game in the regular season
    regular = shots[shots.phase == "RS"]
    volume = regular.groupby(["team", "shooter"]).agg(attempts=("made", "size"), games=("game_id", "nunique"))
    team_games = regular.groupby("team").game_id.nunique()
    volume = volume[volume.games >= 0.4 * volume.index.get_level_values("team").map(team_games)]
    volume["per_game"] = volume.attempts / volume.games
    top = volume.reset_index().sort_values("per_game", ascending=False).drop_duplicates("team") \
        .set_index("team").shooter

    # each shot's stint: the last stint of its game and period that started at or before it
    stints["at"] = stints.period * 10000.0 - stints.start_clock
    shots["at"] = shots.period * 10000.0 - shots.clock
    placed = pd.merge_asof(shots.sort_values("at"), stints.sort_values("at")[["game_id", "at", *SLOTS_H, *SLOTS_A]],
                           on="at", by="game_id", direction="backward")
    option = placed.team.map(top).to_numpy()
    on_floor = (placed[[*SLOTS_H, *SLOTS_A]].to_numpy() == option[:, None]).any(axis=1)
    placed["top_on"] = on_floor
    placed["by_top"] = placed.shooter.to_numpy() == option

    def measures(part: pd.DataFrame) -> dict:
        makes = part[part.made == 1]
        first = part[part.attempt == 1]
        with_top = part[part.top_on]
        return dict(shots=len(part), assisted_share=makes.assisted.mean(),
                    seconds_to_first_shot=first.seconds_in.mean(),
                    transition_share=(first.context == "transition").mean(),
                    late_clock_share=(first.context == "s20_plus").mean(),
                    top_option_share=with_top.by_top.mean() if len(with_top) else np.nan)

    rows = []
    for phase in phases:
        part = placed[placed.phase == phase]
        rows.append(dict(season=season, setting="playoffs" if phase == "PO" else "regular season", **measures(part)))
        rows.append(dict(season=season, setting=f"{phase} late and close", **measures(part[part.late])))
        rows.append(dict(season=season, setting=f"{phase} the rest", **measures(part[~part.late])))
    # pace: possessions per 48 minutes, a game's minutes from its last period
    per_game = stints.groupby(["phase", "game_id"]).agg(poss=("poss_h", "sum"), poss_a=("poss_a", "sum"),
                                                        periods=("period", "max"))
    per_game["pace"] = (per_game.poss + per_game.poss_a) / 2 * 48 / (48 + 5 * (per_game.periods - 4).clip(lower=0))
    for phase, value in per_game.groupby("phase").pace.mean().items():
        for row in rows:
            if row["setting"] == ("playoffs" if phase == "PO" else "regular season"):
                row["pace"] = float(value)
    return rows


def main() -> int:
    use_utf8()
    wd.low_priority()
    cfg = wd.config()
    rows, started = [], time.time()
    for season in range(1997, 2027):
        rows += season_rows(season, cfg)
        print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(wd.OUT / "settings_by_season.csv", index=False)
    pd.set_option("display.width", 250)
    measures = ["assisted_share", "seconds_to_first_shot", "transition_share", "late_clock_share", "top_option_share",
                "pace"]
    wide = table.set_index(["season", "setting"])[measures].unstack("setting")
    for label, lo, hi in ERAS:
        part = wide[(wide.index >= lo) & (wide.index <= hi)]
        out = []
        for a, b, name in (("playoffs", "regular season", "playoffs minus regular season"),
                           ("RS late and close", "RS the rest", "regular season: late and close minus the rest"),
                           ("PO late and close", "PO the rest", "playoffs: late and close minus the rest")):
            for m in measures:
                if (m, a) not in part.columns or part[(m, a)].notna().sum() == 0:
                    continue
                diff = (part[(m, a)] - part[(m, b)]).dropna()
                out.append(dict(comparison=name, measure=m, first=part[(m, a)].mean(), second=part[(m, b)].mean(),
                                difference=diff.mean(), standard_error=diff.std(ddof=1) / np.sqrt(len(diff)),
                                seasons_above_0=int((diff > 0).sum()), seasons=len(diff)))
        print(f"\n== {label}")
        print(pd.DataFrame(out).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
