"""Read-only, after the result: where does experiment 147's year-over-year softness at the team-game level come from?
(`yoy147.py`: on the 16 readings whose predicting ratings are of 2018 on, the team-game squared error is +0.040 against
the incumbent's, 6 of 16 better, while the stint error is -0.026, 11 of 16.)  Not registered beforehand: a look at
what the build did, to be read as such.

1. How much the new table moves each team's defense as a whole: the possession-weighted mean, over the team's
   defensive stints, of the five defenders' summed change in defense rating, points per 100.
2. Three made-up tables for the year-over-year test, each today's ratings (`rd143`) changed on defense in 2018-2026:
     teamkept147    the new defense ratings with each team's whole move taken back out: a fifth of his team's move off
                    every defender (a traded player by his possessions with each team), so only the split of credit
                    among teammates is new
     cover147       today's plus the part of each player's move that follows harder cover (the season's weighted
                    least-squares fit of the move on the two inputs)
     turnovers147   today's plus the part that follows turnovers forced on his own man
   and check 63 on each against the incumbent, split as yoy147.py splits it.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/teamshift147.py [--name wing147]

`--name wing147b` reads the rebuild's table and writes teamkept147b, cover147b and turnovers147b.
"""
import argparse
import subprocess
import sys

import numpy as np
import pandas as pd

from openrapm import second_prior
from openrapm.commands.build import season_lineup_rows
from openrapm.data.config import load_config
from openrapm.data.matchups import matchup_defence_inputs

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
SEASONS = range(2018, 2027)
GUARDED, TURNOVERS = second_prior.MATCHUP_DEFENCE
KINDS = ("teamkept", "cover", "turnovers")
MEASURES = {"tg": "team-game", "mse": "stint", "calib_side": "stint, each side rescaled"}


def team_moves(stints: pd.DataFrame, change: pd.Series):
    """(team -> the team's whole move per 100, player -> a fifth of his teams' moves weighted by his possessions)."""
    five = stints[second_prior.DEF].to_numpy(np.int64)
    moved = change.reindex(five.ravel()).fillna(0.0).to_numpy(float).reshape(-1, 5).sum(axis=1)
    poss = stints.poss.to_numpy(float)
    frame = pd.DataFrame({"team": stints.team_def.to_numpy(), "top": moved * poss, "poss": poss})
    by_team = frame.groupby("team")[["top", "poss"]].sum()
    team = by_team.top / by_team.poss
    long = pd.DataFrame({"player_id": five.ravel(), "team": np.repeat(stints.team_def.to_numpy(), 5),
                         "poss": np.repeat(poss, 5)})
    long["fifth"] = long.team.map(team).to_numpy(float) / 5.0 * long.poss
    by_player = long.groupby("player_id")[["fifth", "poss"]].sum()
    return team, by_player.fifth / by_player.poss


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--name", default="wing147")
    args = parser.parse_args()
    suffix = args.name.removeprefix("wing")
    kept_name, cover_name, turnovers_name = (f"{kind}{suffix}" for kind in KINDS)
    TABLES = (kept_name, cover_name, turnovers_name)
    cfg = load_config()
    today = pd.read_parquet("outputs/season_ratings_rd143.parquet")
    new = pd.read_parquet(f"outputs/season_ratings_{args.name}.parquet")
    panel = pd.read_parquet("outputs/season_panel.parquet", columns=None)
    made = {name: today.copy() for name in TABLES}
    spreads = []
    for season in SEASONS:
        base = today[today.season == season].set_index("player_id")
        cand = new[new.season == season].set_index("player_id").reindex(base.index)
        change = (cand.rating_def - base.rating_def).fillna(0.0)
        stints = season_lineup_rows(cfg, season)
        team, fifth = team_moves(stints, change)
        kept = change - fifth.reindex(change.index).fillna(0.0)
        left, _ = team_moves(stints, kept)
        spreads.append({"season": season, "teams": len(team), "spread of the teams' moves": team.std(ddof=0),
                        "largest rise": team.max(), "largest fall": team.min(),
                        "spread left in teamkept": left.std(ddof=0)})
        offence = panel[(panel.side == "O") & (panel.season == season) & (panel.possessions > 0)]
        inputs = matchup_defence_inputs(cfg, season, stints, offence).reindex(change.index)
        have = inputs.notna().all(axis=1).to_numpy() & (base.poss_def.to_numpy(float) > 0)
        weights = base.poss_def.to_numpy(float)[have]
        x = inputs.to_numpy(float)[have]
        centre = np.average(x, axis=0, weights=weights)
        design = np.column_stack([np.ones(have.sum()), x - centre])
        root = np.sqrt(weights)[:, None]
        coef, *_ = np.linalg.lstsq(design * root, change.to_numpy(float)[have] * root[:, 0], rcond=None)
        parts = {cover_name: np.zeros(len(change)), turnovers_name: np.zeros(len(change))}
        parts[cover_name][have] = coef[1] * (x[:, 0] - centre[0])
        parts[turnovers_name][have] = coef[2] * (x[:, 1] - centre[1])
        fitted = design @ coef
        spreads[-1].update({"move per unit of harder cover": coef[1], "move per unit of turnovers forced": coef[2],
                            "share of the moves the two explain": 1.0 - np.sum(weights * (change.to_numpy(float)[have] - fitted) ** 2)
                            / np.sum(weights * (change.to_numpy(float)[have] - np.average(change.to_numpy(float)[have], weights=weights)) ** 2)})
        rows = today.season == season
        for name, moved in ((kept_name, kept.to_numpy(float)), *parts.items()):
            table = made[name]
            ids = table.loc[rows, "player_id"].to_numpy()
            table.loc[rows, "rating_def"] = (base.rating_def.reindex(ids).to_numpy(float)
                                             + pd.Series(moved, index=change.index).reindex(ids).to_numpy(float))
        if season == 2026:
            print("2026: each team's whole move on defense, points per 100, the five largest either way")
            print(pd.concat([team.sort_values().head(5), team.sort_values().tail(5)]).round(3).to_string())
    print("\nhow far the new table moves whole teams on defense, points per 100")
    print(pd.DataFrame(spreads).round(3).to_string(index=False))
    rows = []
    for name in TABLES:
        table = made[name]
        table["rating_total"] = table.rating_off + table.rating_def
        table.to_parquet(f"outputs/season_ratings_{name}.parquet", index=False)
        done = subprocess.run([sys.executable, "scripts/checks/63_yoy.py",
                               f"--rankings={name}=outputs/season_ratings_{name}.parquet,"
                               "incumbent=outputs/season_ratings_rd143.parquet", "--ref=incumbent", f"--tag={name}",
                               "--splits="], capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            print(done.stdout[-2000:], done.stderr[-2000:])
            raise SystemExit(f"check 63 failed on {name}")
        frame = pd.read_parquet(f"outputs/yoy_{name}.parquet")
        frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
        frame["train"] = frame.train.astype(int)
        frame[["name", "direction"]] = frame.system.str.split(":", expand=True)
        keys = ["held_out", "train", "direction"]
        diff = (frame[frame.name == name].set_index(keys)[list(MEASURES)]
                - frame[frame.name == "incumbent"].set_index(keys)[list(MEASURES)]).reset_index()
        late = diff[diff.train >= 2018]
        for column, measure in MEASURES.items():
            season_means = late.groupby("held_out")[column].mean()
            se = season_means.std(ddof=1) / np.sqrt(len(season_means))
            rows.append({"table": name, "error": measure, "mean change": late[column].mean(), "standard error": se,
                         "in standard errors": season_means.mean() / se,
                         "readings better": int((late[column] < 0).sum()), "of": len(late)})
    print("\nyear over year on the 16 readings whose predicting ratings are of 2018 on; below 0 is better")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
