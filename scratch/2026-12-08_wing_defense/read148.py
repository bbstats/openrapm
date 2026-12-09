"""Read-only: experiment 148's registered readings in one place (notes/DECISIONS.md, "Experiment 148").

The arms, all in the test setting: today's (rd143), the Box Adj arm (wing147b, experiment 147's rebuild: the two
matchup inputs in Box Adj's line), the prior arm (prior148: the two inputs in the box-score prior's defensive booster),
the prior arm's control (prior148p: the two inputs shuffled among each season's players) and the noise control
(noise_rd143).

  1. the within-season WOWY test (check 151's season files: every stint, the shipped stage), 2018-2026 by season: each
     arm's error less today's; the prior arm against its control; the prior arm against the Box Adj arm, as built and
     with the control's change taken off
  2. the year-over-year test (check 63's files) on the 16 readings whose predicting ratings are of 2018 on
  3. the 2026 top 20 of each arm
  4. the moves on defense among regulars of 2018-2026 (1,000 or more defensive possessions): their size, how far the
     two arms move the same players, and how each arm's move follows the two inputs

    .venv/Scripts/python scratch/2026-12-08_wing_defense/read148.py
Writes outputs/csv/read148_within.csv, read148_pairs.csv, read148_yoy.csv, read148_top20_2026.csv, read148_moves.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
CSV = OUT / "csv"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

TODAY, BOX_ADJ, PRIOR, CONTROL, NOISE = "rd143", "wing147b", "prior148", "prior148p", "noise_rd143"
LABEL = {TODAY: "today's", BOX_ADJ: "Box Adj arm", PRIOR: "prior arm", CONTROL: "prior arm's control",
         NOISE: "noise control"}
SEASONS = list(range(2018, 2027))
INPUTS = ["attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"]
REGULAR = 1000


def season_errors() -> pd.DataFrame:
    """season x system: check 151's error at the shipped stage over every stint, and on the DNP team-games' stints."""
    frames = [pd.read_csv(CSV / f"wowy_{tag}_seasons.csv") for tag in (PRIOR, CONTROL)]
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(["system", "season", "stage", "slice"])
    return frame


def paired(errors: pd.DataFrame, a: str, b: str, seasons, stage="step4", piece="all") -> dict:
    part = errors[(errors.stage == stage) & (errors.slice == piece) & errors.season.isin(seasons)]
    wide = part.pivot(index="season", columns="system", values="error")
    diff = (wide[a] - wide[b]).dropna()
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return {"mean": diff.mean(), "se": se, "in_se": diff.mean() / se if se > 0 else np.nan,
            "better": int((diff < -1e-9).sum()), "worse": int((diff > 1e-9).sum()), "seasons": len(diff),
            "by_season": diff}


def within(errors: pd.DataFrame) -> None:
    print("\n=== 1. the within-season WOWY test, every stint, the shipped stage; below 0 is better ===")
    rows, by_season = [], {}
    comparisons = [(f"{LABEL[BOX_ADJ]} less today's", BOX_ADJ, TODAY), (f"{LABEL[PRIOR]} less today's", PRIOR, TODAY),
                   (f"{LABEL[CONTROL]} less today's", CONTROL, TODAY), (f"{LABEL[NOISE]} less today's", NOISE, TODAY),
                   ("prior arm less its control", PRIOR, CONTROL), ("prior arm less Box Adj arm", PRIOR, BOX_ADJ)]
    for stage, piece in (("step4", "all"), ("step4", "dnp"), ("step3", "all")):
        for label, a, b in comparisons:
            got = paired(errors, a, b, SEASONS, stage, piece)
            rows.append({"stage": stage, "stints": piece, "comparison": label, "mean change": got["mean"],
                         "standard error": got["se"], "in standard errors": got["in_se"],
                         "seasons better": got["better"], "seasons worse": got["worse"], "seasons": got["seasons"]})
            if (stage, piece) == ("step4", "all"):
                by_season[label] = got["by_season"]
        # the head to head with what two more columns cost by themselves taken off the prior arm
        part = errors[(errors.stage == stage) & (errors.slice == piece) & errors.season.isin(SEASONS)]
        wide = part.pivot(index="season", columns="system", values="error")
        diff = ((wide[PRIOR] - wide[CONTROL]) - (wide[BOX_ADJ] - wide[TODAY])).dropna()
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        rows.append({"stage": stage, "stints": piece, "comparison": "prior arm over its control, less Box Adj arm over today's",
                     "mean change": diff.mean(), "standard error": se, "in standard errors": diff.mean() / se,
                     "seasons better": int((diff < -1e-9).sum()), "seasons worse": int((diff > 1e-9).sum()),
                     "seasons": len(diff)})
        if (stage, piece) == ("step4", "all"):
            by_season["prior arm over its control, less Box Adj arm over today's"] = diff
    table = pd.DataFrame(rows)
    table.to_csv(CSV / "read148_pairs.csv", index=False)
    print(table.round(4).to_string(index=False))
    seasons = pd.DataFrame(by_season).round(4)
    seasons.index = [f"{season - 1}-{str(season)[2:]}" for season in seasons.index]
    seasons.to_csv(CSV / "read148_within.csv")
    print("\nby season, the shipped stage, every stint:")
    print(seasons.to_string())
    print("\nthe seasons before 2018, which are today's rows and fold files; each arm less today's:")
    early = []
    for label, seasons_ in (("1997-2012", range(1997, 2013)), ("2013-2017", range(2013, 2018))):
        for arm in (BOX_ADJ, PRIOR, CONTROL):
            got = paired(errors, arm, TODAY, list(seasons_))
            early.append({"seasons": label, "arm": LABEL[arm], "mean change": got["mean"],
                          "largest season": got["by_season"].abs().max()})
    print(pd.DataFrame(early).round(5).to_string(index=False))


def year_over_year() -> None:
    print("\n=== 2. the year-over-year test, the 16 readings whose predicting ratings are of 2018 on; below 0 is "
          "better ===")
    measures = {"tg": "team-game", "mse": "stint", "calib_side": "stint, each side rescaled"}
    rows = []
    for tag, label in ((BOX_ADJ, "Box Adj arm, as built"), ("matched147b", "Box Adj arm, matched width"),
                       (PRIOR, "prior arm, as built"), (f"matched_{PRIOR}", "prior arm, matched width"),
                       (CONTROL, "prior arm's control, as built"),
                       (f"matched_{CONTROL}", "prior arm's control, matched width")):
        path = OUT / f"yoy_{tag}.parquet"
        if not path.exists():
            print(f"  {path.name} is not on disk")
            continue
        frame = pd.read_parquet(path)
        frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
        frame["train"] = frame.train.astype(int)
        frame[["name", "direction"]] = frame.system.str.split(":", expand=True)
        keys = ["held_out", "train", "direction"]
        mine = frame[frame.name == tag].set_index(keys)
        base = frame[frame.name == "incumbent"].set_index(keys)
        diff = (mine[list(measures)] - base[list(measures)]).reset_index()
        late = diff[diff.train >= 2018]
        record = {"table": label, "readings": len(late)}
        for column, measure in measures.items():
            season = late.groupby("held_out")[column].mean()      # two readings of one scored season share its games
            se = season.std(ddof=1) / np.sqrt(len(season))
            record[f"{measure}"] = late[column].mean()
            record[f"{measure}, in standard errors"] = season.mean() / se      # as yoy147.py reads it
            record[f"{measure}, better"] = int((late[column] < 0).sum())
        record["all 56, team-game"] = diff["tg"].mean()
        rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(CSV / "read148_yoy.csv", index=False)
    print(table.round(4).to_string(index=False))


def tables() -> dict:
    return {arm: pd.read_parquet(OUT / f"season_ratings_{arm}.parquet") for arm in (TODAY, BOX_ADJ, PRIOR, CONTROL)}


def top20(ratings: dict) -> None:
    print("\n=== 3. 2026: the top 20 of each arm, test tables ===")
    keys = ["player_id", "player_name"]
    frames = {arm: table[table.season == 2026].set_index("player_id") for arm, table in ratings.items()}
    tops = {arm: set(frame.rating_total.nlargest(20).index) for arm, frame in frames.items()}
    union = sorted(set().union(*tops.values()), key=lambda player: -frames[TODAY].rating_total[player])
    out = pd.DataFrame({"player": frames[TODAY].player_name.reindex(union)})
    for arm in (TODAY, BOX_ADJ, PRIOR, CONTROL):
        out[f"total, {LABEL[arm]}"] = frames[arm].rating_total.reindex(union)
    for arm in (BOX_ADJ, PRIOR, CONTROL):
        out[f"defense move, {LABEL[arm]}"] = (frames[arm].rating_def - frames[TODAY].rating_def).reindex(union)
        out[f"in top 20, {LABEL[arm]}"] = [player in tops[arm] for player in union]
    out.insert(1, "in top 20, today's", [player in tops[TODAY] for player in union])
    out.to_csv(CSV / "read148_top20_2026.csv", index=False)
    print(out.round(2).to_string(index=False))
    for arm in (BOX_ADJ, PRIOR, CONTROL):
        came = [frames[arm].player_name[player] for player in tops[arm] - tops[TODAY]]
        left = [frames[TODAY].player_name[player] for player in tops[TODAY] - tops[arm]]
        move = (frames[arm].rating_total - frames[TODAY].rating_total).reindex(union)
        big = [f"{frames[TODAY].player_name[player]} {value:+.2f}" for player, value in move.items()
               if abs(value) >= 0.5]
        print(f"  {LABEL[arm]}: in {came or 'nobody'}, out {left or 'nobody'}, moved 0.5 or more: {big or 'nobody'}")
    _ = keys


def moves(ratings: dict) -> None:
    print("\n=== 4. regulars of 2018-2026 (1,000 or more defensive possessions): the move on defense against "
          "today's ===")
    today = ratings[TODAY]
    today = today[today.season.isin(SEASONS) & (today.poss_def >= REGULAR)].set_index(["season", "player_id"])
    frame = today[["player_name", "poss_def", "rating_def", "rating_off", "prior_def", "u_def"]].copy()
    for arm in (BOX_ADJ, PRIOR, CONTROL):
        table = ratings[arm].set_index(["season", "player_id"]).reindex(frame.index)
        frame[f"move_{arm}"] = table.rating_def - frame.rating_def
        frame[f"offense_move_{arm}"] = table.rating_off - frame.rating_off
        frame[f"prior_move_{arm}"] = table.prior_def - frame.prior_def
        frame[f"games_move_{arm}"] = table.u_def - frame.u_def
    panel = pd.read_parquet(OUT / "prior148" / "season_panel.parquet", columns=["season", "player_id", "side", *INPUTS])
    panel = panel[panel.side == "D"].set_index(["season", "player_id"])[INPUTS]
    frame = frame.join(panel)
    frame.reset_index().to_csv(CSV / "read148_moves.csv", index=False)
    rows = []
    for arm in (BOX_ADJ, PRIOR, CONTROL):
        move = frame[f"move_{arm}"]
        record = {"arm": LABEL[arm], "regulars": len(move), "median move": move.abs().median(),
                  "ninetieth percentile": move.abs().quantile(0.9), "largest": move.abs().max(),
                  "moved 0.1 or more": int((move.abs() >= 0.1).sum()),
                  "largest offense move": frame[f"offense_move_{arm}"].abs().max()}
        both = frame[[f"move_{arm}", *INPUTS]].dropna()
        for name, short in zip(INPUTS, ("harder cover", "turnovers forced")):
            record[f"follows {short}"] = np.corrcoef(both[f"move_{arm}"], both[name])[0, 1]
        rows.append(record)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pairs = [(BOX_ADJ, PRIOR), (PRIOR, CONTROL), (BOX_ADJ, CONTROL)]
    print("\nhow far two arms move the same regulars, the correlation of their moves on defense:")
    for a, b in pairs:
        both = frame[[f"move_{a}", f"move_{b}"]].dropna()
        print(f"  {LABEL[a]} and {LABEL[b]}: {np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]:+.3f}")
    print("\nthe spread of the move among the regulars, standard deviation: the rating, its prior part (the "
          "box-score prior and Box Adj together, after the shrink) and its games' part:")
    parts = []
    for arm in (BOX_ADJ, PRIOR, CONTROL):
        parts.append({"arm": LABEL[arm], "rating": frame[f"move_{arm}"].std(),
                      "prior part": frame[f"prior_move_{arm}"].std(),
                      "games' part": frame[f"games_move_{arm}"].std(),
                      "prior part's move with the games' part's": np.corrcoef(
                          frame[f"prior_move_{arm}"].fillna(0), frame[f"games_move_{arm}"].fillna(0))[0, 1]})
    print(pd.DataFrame(parts).round(3).to_string(index=False))
    last = frame.xs(2026, level="season")
    for arm in (BOX_ADJ, PRIOR):
        move = last[f"move_{arm}"].dropna().sort_values()
        names = last.player_name
        print(f"\n2026, {LABEL[arm]}: largest rises on defense "
              + ", ".join(f"{names[player]} {value:+.2f}" for player, value in move.tail(8)[::-1].items()))
        print(f"2026, {LABEL[arm]}: largest falls on defense "
              + ", ".join(f"{names[player]} {value:+.2f}" for player, value in move.head(8).items()))


def main() -> int:
    errors = season_errors()
    within(errors)
    year_over_year()
    ratings = tables()
    top20(ratings)
    moves(ratings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
