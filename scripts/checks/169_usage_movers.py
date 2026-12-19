"""Usage RAPM, the summer movers test: does season N's usage score predict a player's share on a new team?

For every pair of seasons N and N+1, 1997 to 2027: fit season N, then grade players who changed teams over the
summer on their season N+1 plays.  A player's predicted chance of using a play in N+1 comes from his and his four
teammates' season N numbers only; other seasons grade the scores, they never feed one.

Graded rows: N+1 lineup rows whose five players all had 300+ plays on the floor in season N, so every method
sees the same known teammates.  A graded player had 600+ plays on the floor in N, 300+ graded plays in N+1, and
one team in each season.
    movers   a different team in N+1
    stayers  the same team in N+1, the control

Methods, each a predicted share of his graded N+1 plays
    last_raw       his season N raw share, the new teammates ignored
    rescaled_raw   season N raw shares rescaled within each N+1 lineup: his over the five's total
    model_roster   season N scores, each roster's average player at league average
    model_plays    season N scores, each team's plays-weighted average player at league average

    python scripts/checks/169_usage_movers.py
"""
import numpy as np
import pandas as pd

from openrapm import usage
from openrapm.data import usage_files

FIRST, LAST = 1997, 2027
MIN_PLAYS_N = 600
KNOWN = 300
MIN_GRADED = 300
METHODS = ["last_raw", "rescaled_raw", "model_roster", "model_plays"]
ERAS = [(1998, 2006), (2007, 2016), (2017, 2027)]


def season(year):
    lineup, used = usage.lineup_counts(usage_files.season_stints(year))
    table = usage.fit(lineup, used).merge(usage_files.player_teams(year), on="player_id", how="left")
    table["score_plays"] = usage.plays_average(table).fillna(table["score"])
    return table.set_index("player_id"), lineup, used


def grade_pair(before, after, lineup, used, year):
    known = before[before["plays_on_floor"] >= KNOWN]
    rows = np.isin(lineup, known.index).all(1)
    lineup, used = lineup[rows], used[rows]
    plays = used.sum(1)

    def pick(col):
        return known[col].reindex(lineup.ravel()).to_numpy().reshape(lineup.shape)

    def chances(score):
        e = np.exp(score - score.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    raw = pick("raw_share")
    expected = {"rescaled_raw": raw / raw.sum(1, keepdims=True),
                "model_roster": chances(pick("score")), "model_plays": chances(pick("score_plays"))}
    long = pd.DataFrame({"player_id": lineup.ravel(), "plays": np.repeat(plays, 5), "used": used.ravel(),
                         **{m: (p * plays[:, None]).ravel() for m, p in expected.items()}})
    graded = long.groupby("player_id").sum()
    graded = graded.join(before[["raw_share", "plays_on_floor", "team_id", "n_teams"]].add_suffix("_n"))
    graded = graded.join(after[["team_id", "n_teams", "firstName", "familyName"]])
    graded = graded[(graded["plays_on_floor_n"] >= MIN_PLAYS_N) & (graded["plays"] >= MIN_GRADED)
                    & (graded["n_teams_n"] == 1) & (graded["n_teams"] == 1)].copy()
    graded["actual"] = graded["used"] / graded["plays"]
    graded["last_raw"] = graded["raw_share_n"]
    for m in expected:
        graded[m] = graded[m] / graded["plays"]
    graded["group"] = np.where(graded["team_id"] == graded["team_id_n"], "stayers", "movers")
    graded["season"] = year + 1
    return graded.reset_index()


def summary(frame, base="rescaled_raw"):
    lines = []
    floor = 100 * np.sqrt((frame["actual"] * (1 - frame["actual"]) / frame["plays"]).mean())
    for m in METHODS:
        err = frame[m] - frame["actual"]
        diff = err ** 2 - (frame[base] - frame["actual"]) ** 2
        z = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
        by_season = frame.assign(sq=err ** 2, sq_base=(frame[base] - frame["actual"]) ** 2).groupby("season")
        won = int((by_season["sq"].mean() < by_season["sq_base"].mean()).sum())
        predicted_change = frame[m] - frame["raw_share_n"]
        slope = (np.polyfit(predicted_change, frame["actual"] - frame["raw_share_n"], 1)[0]
                 if predicted_change.std() > 0 else np.nan)
        lines.append({"method": m, "players": len(frame), "rmse_pts": 100 * np.sqrt((err ** 2).mean()),
                      "bias_pts": 100 * err.mean(), "vs_rescaled_z": z, "seasons_won": won,
                      "seasons": frame["season"].nunique(), "change_slope": slope, "noise_floor_pts": floor})
    return pd.DataFrame(lines)


def main():
    tables = {}
    graded = []
    for year in range(FIRST, LAST):
        if year not in tables:
            tables[year] = season(year)
        tables[year + 1] = season(year + 1)
        before, _, _ = tables[year]
        after, lineup, used = tables[year + 1]
        graded.append(grade_pair(before, after, lineup, used, year))
        tables.pop(year)
        print(f"{year} to {year + 1}: {(graded[-1]['group'] == 'movers').sum()} movers, "
              f"{(graded[-1]['group'] == 'stayers').sum()} stayers", flush=True)
    graded = pd.concat(graded, ignore_index=True)
    graded.to_csv("outputs/usage_movers.csv", index=False)
    pd.set_option("display.width", 220)
    fmt = {"rmse_pts": "{:.2f}".format, "bias_pts": "{:+.2f}".format, "vs_rescaled_z": "{:+.1f}".format,
           "change_slope": "{:.2f}".format, "noise_floor_pts": "{:.2f}".format}
    for group in ["movers", "stayers"]:
        frame = graded[graded["group"] == group]
        print(f"\n{group}, every season")
        print(summary(frame).to_string(index=False, formatters=fmt))
        for lo, hi in ERAS:
            print(f"\n{group}, seasons graded {lo} to {hi}")
            print(summary(frame[frame["season"].between(lo, hi)]).to_string(index=False, formatters=fmt))
    movers = graded[graded["group"] == "movers"].copy()
    movers["player"] = movers["firstName"].str[0] + ". " + movers["familyName"]
    movers["predicted_change"] = movers["model_roster"] - movers["raw_share_n"]
    movers["actual_change"] = movers["actual"] - movers["raw_share_n"]
    show = ["season", "player", "raw_share_n", "model_roster", "rescaled_raw", "actual", "predicted_change",
            "actual_change"]
    pct = "{:.1%}".format
    f2 = {c: pct for c in ["raw_share_n", "model_roster", "rescaled_raw", "actual"]}
    f2.update({"predicted_change": "{:+.1%}".format, "actual_change": "{:+.1%}".format})
    print("\nmovers with the biggest predicted rise")
    print(movers.sort_values("predicted_change", ascending=False)[show].head(12).to_string(index=False, formatters=f2))
    print("\nmovers with the biggest predicted drop")
    print(movers.sort_values("predicted_change")[show].head(12).to_string(index=False, formatters=f2))


if __name__ == "__main__":
    main()
