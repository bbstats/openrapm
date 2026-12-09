"""Read-only: experiment 149's registered readings 2 to 5 in one place (notes/DECISIONS.md, "Experiment 149"; reading
1, the inputs themselves, is inputs149.py's).

The arms, all in the test setting: today's (rd143), the Box Adj arm before the repair (wing147b: the two matchup
inputs as counted), the repaired arm (wing149: a player of few matchup possessions padded on both) and the rebuild
with nothing changed (noise_rd143).

  0. a check that the folds and the season table read the padded inputs: Box Adj's part on defense of the players
     under 100 defensive possessions, each arm against today's
  2. the ratings: the player-seasons under 100 defensive possessions that move 0.5 or more on defense against
     today's, each one named with his possessions and his two padded inputs
  3. the within-season WOWY test (check 151's season file: every stint, the shipped stage), 2018-2026 by season
  4. the year-over-year test (check 63's files): the 16 readings whose predicting ratings are of 2018 on, and the
     guard over all 56
  5. the regulars' moves on defense, the repaired arm against the arm before the repair and both against today's;
     2026's top 20 of each arm and its largest moves on defense

    .venv/Scripts/python scratch/2026-12-08_wing_defense/read149.py
Writes outputs/csv/read149_small.csv, read149_within.csv, read149_pairs.csv, read149_yoy.csv, read149_top20_2026.csv,
read149_moves.csv.
"""
import os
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
pd.set_option("display.max_rows", 300)

# READ149_ARM names another arm in the repaired arm's place, to try the script on a build already on disk
TODAY, BEFORE, REPAIRED, NOISE = "rd143", "wing147b", os.environ.get("READ149_ARM", "wing149"), "noise_rd143"
LABEL = {TODAY: "today's", BEFORE: "before the repair", REPAIRED: "repaired", NOISE: "nothing changed"}
SEASONS = list(range(2018, 2027))
COVER, FORCED = "attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"
REGULAR, SMALL, BIG_MOVE = 1000, 100, 0.5
KEYS = ["season", "player_id"]


def label_of(season: int) -> str:
    return f"{season - 1}-{str(season)[2:]}"


def fold_check() -> bool:
    """Box Adj's part on defense in the folds' player files, each arm less today's, among the fold players under 100
    defensive possessions in the fit games.  As counted it reaches past 1; padded it cannot.  Returns whether the
    repaired arm's folds read the padded inputs."""
    print("=== 0. do the repaired arm's folds read the padded inputs?  Box Adj's part on defense less today's, the "
          "fold players under 100 defensive possessions in the fit games, 2018-2026 ===")
    columns = ["side", "player_id", "poss_def", "second_prior_raw_def"]
    rows = []
    for season in SEASONS:
        for path in sorted((OUT / "within" / f"{TODAY}_within").glob(f"players_{season}_r*_f*.parquet")):
            base = pd.read_parquet(path, columns=columns)
            base = base[base.side == "D"].set_index("player_id")
            record = {"season": season, "fold": path.stem, "players": int((base.poss_def < SMALL).sum())}
            for arm in (BEFORE, REPAIRED):
                other = pd.read_parquet(OUT / "within" / f"{arm}_within" / path.name, columns=columns)
                other = other[other.side == "D"].set_index("player_id").reindex(base.index)
                gap = (other.second_prior_raw_def - base.second_prior_raw_def)[base.poss_def < SMALL].abs()
                record[f"{arm} largest"] = gap.max()
                record[f"{arm} half or more"] = int((gap >= BIG_MOVE).sum())
            rows.append(record)
    table = pd.DataFrame(rows)
    by = table.groupby("season").agg(**{
        "folds": ("fold", "size"), "players": ("players", "sum"),
        f"{LABEL[BEFORE]}, largest": (f"{BEFORE} largest", "max"),
        f"{LABEL[BEFORE]}, 0.5 or more": (f"{BEFORE} half or more", "sum"),
        f"{LABEL[REPAIRED]}, largest": (f"{REPAIRED} largest", "max"),
        f"{LABEL[REPAIRED]}, 0.5 or more": (f"{REPAIRED} half or more", "sum")})
    by.index = [label_of(season) for season in by.index]
    print(by.round(3).to_string())
    before, repaired = table[f"{BEFORE} half or more"].sum(), table[f"{REPAIRED} half or more"].sum()
    ok = repaired * 5 <= before
    print(f"fold players under {SMALL} possessions whose Box Adj part on defense is 0.5 or more from today's: "
          f"{before} {LABEL[BEFORE]}, {repaired} {LABEL[REPAIRED]}: {'the folds read the padded inputs' if ok else 'THE FOLDS DO NOT READ THE PADDED INPUTS'}")
    return bool(ok)


def tables() -> dict:
    return {arm: pd.read_parquet(OUT / f"season_ratings_{arm}.parquet") for arm in (TODAY, BEFORE, REPAIRED)}


def small_players(ratings: dict) -> None:
    print(f"\n=== 2. the player-seasons under {SMALL} defensive possessions, 2018-2026: the move on defense against "
          "today's ===")
    today = ratings[TODAY]
    frame = today[today.season.isin(SEASONS)][KEYS + ["player_name", "poss_def", "rating_def"]].copy()
    for arm in (BEFORE, REPAIRED):
        other = ratings[arm][KEYS + ["rating_def", "box_adj_def"]].rename(
            columns={"rating_def": f"rating_def_{arm}", "box_adj_def": f"box_adj_def_{arm}"})
        frame = frame.merge(other, on=KEYS, how="left")
        frame[f"move_{arm}"] = frame[f"rating_def_{arm}"] - frame.rating_def
    inputs = pd.read_parquet(OUT / "wing149" / "inputs.parquet")
    inputs = inputs[KEYS + [f"{COVER}_built", f"{FORCED}_built", f"{COVER}_padded", f"{FORCED}_padded"]]
    frame = frame.merge(inputs, on=KEYS, how="left")
    small = frame[frame.poss_def < SMALL].copy()
    rows = []
    for arm in (BEFORE, REPAIRED):
        move = small[f"move_{arm}"].dropna()
        rows.append({"arm": LABEL[arm], "player-seasons": len(move), "moved 0.5 or more": int((move.abs() >= BIG_MOVE).sum()),
                     "up": int((move >= BIG_MOVE).sum()), "down": int((move <= -BIG_MOVE).sum()),
                     "moved 0.1 or more": int((move.abs() >= 0.1).sum()), "median move": move.abs().median(),
                     "ninetieth percentile": move.abs().quantile(0.9), "largest": move.abs().max(),
                     "mean move": move.mean()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    show = ["season", "player_name", "poss_def", f"move_{BEFORE}", f"move_{REPAIRED}", f"{COVER}_built",
            f"{COVER}_padded", f"{FORCED}_built", f"{FORCED}_padded"]
    names = {f"move_{BEFORE}": "move before", f"move_{REPAIRED}": "move repaired", f"{COVER}_built": "cover counted",
             f"{COVER}_padded": "cover padded", f"{FORCED}_built": "forced counted", f"{FORCED}_padded": "forced padded"}
    big = small[small[f"move_{REPAIRED}"].abs() >= BIG_MOVE]
    print(f"\nreading 2: {len(big)} player-seasons under {SMALL} defensive possessions move 0.5 or more in the "
          f"repaired arm (the rule: none)")
    if len(big):
        print(big.sort_values(f"move_{REPAIRED}", key=np.abs, ascending=False)[show].rename(columns=names).round(2)
              .to_string(index=False))
    print("\nthe 12 largest moves in the repaired arm among them:")
    print(small.reindex(small[f"move_{REPAIRED}"].abs().sort_values(ascending=False).index)[show].head(12)
          .rename(columns=names).round(2).to_string(index=False))
    print("\nthe 12 largest moves before the repair, and the same players repaired:")
    print(small.reindex(small[f"move_{BEFORE}"].abs().sort_values(ascending=False).index)[show].head(12)
          .rename(columns=names).round(2).to_string(index=False))
    small[show].to_csv(CSV / "read149_small.csv", index=False)
    print("\nby defensive possessions, every player-season of 2018-2026: the move on defense against today's")
    groups = [(-1, 20, "20 or fewer"), (20, 99, "21 to 99"), (99, 299, "100 to 299"), (299, 999, "300 to 999"),
              (999, np.inf, "1,000 or more")]
    by = []
    for low, high, label in groups:
        part = frame[(frame.poss_def > low) & (frame.poss_def <= high)]
        record = {"defensive possessions": label, "player-seasons": len(part)}
        for arm in (BEFORE, REPAIRED):
            move = part[f"move_{arm}"].dropna()
            record[f"{LABEL[arm]}, mean"] = move.mean()
            record[f"{LABEL[arm]}, median size"] = move.abs().median()
            record[f"{LABEL[arm]}, largest"] = move.abs().max()
            record[f"{LABEL[arm]}, 0.5 or more"] = int((move.abs() >= BIG_MOVE).sum())
        by.append(record)
    print(pd.DataFrame(by).round(3).to_string(index=False))


def paired(errors: pd.DataFrame, a: str, b: str, seasons, stage="step4", piece="all") -> dict:
    part = errors[(errors.stage == stage) & (errors.slice == piece) & errors.season.isin(seasons)]
    wide = part.pivot(index="season", columns="system", values="error")
    diff = (wide[a] - wide[b]).dropna()
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return {"mean": diff.mean(), "se": se, "in_se": diff.mean() / se if se > 0 else np.nan,
            "better": int((diff < -1e-9).sum()), "worse": int((diff > 1e-9).sum()), "seasons": len(diff),
            "by_season": diff}


def within() -> None:
    print("\n=== 3. the within-season WOWY test, every stint, the shipped stage; below 0 is better ===")
    errors = pd.read_csv(CSV / f"wowy_{REPAIRED}_seasons.csv").drop_duplicates(["system", "season", "stage", "slice"])
    comparisons = [(f"{LABEL[REPAIRED]} less today's", REPAIRED, TODAY),
                   (f"{LABEL[BEFORE]} less today's", BEFORE, TODAY),
                   (f"{LABEL[NOISE]} less today's", NOISE, TODAY),
                   (f"{LABEL[REPAIRED]} less {LABEL[BEFORE]}", REPAIRED, BEFORE)]
    rows, by_season = [], {}
    for stage, piece in (("step4", "all"), ("step4", "dnp"), ("step3", "all")):
        for label, a, b in comparisons:
            got = paired(errors, a, b, SEASONS, stage, piece)
            rows.append({"stage": stage, "stints": piece, "comparison": label, "mean change": got["mean"],
                         "standard error": got["se"], "in standard errors": got["in_se"],
                         "seasons better": got["better"], "seasons worse": got["worse"], "seasons": got["seasons"]})
            if (stage, piece) == ("step4", "all"):
                by_season[label] = got["by_season"]
    table = pd.DataFrame(rows)
    table.to_csv(CSV / "read149_pairs.csv", index=False)
    print(table.round(4).to_string(index=False))
    seasons = pd.DataFrame(by_season).round(4)
    seasons.index = [label_of(season) for season in seasons.index]
    seasons.to_csv(CSV / "read149_within.csv")
    print("\nby season, the shipped stage, every stint:")
    print(seasons.to_string())
    rule = paired(errors, REPAIRED, TODAY, SEASONS)
    head = paired(errors, REPAIRED, BEFORE, SEASONS)
    print(f"\nreading 3, against today's: {rule['mean']:+.4f}, {rule['in_se']:+.2f} standard errors, "
          f"{rule['better']} of {rule['seasons']} seasons better; the rule, 2 standard errors or more and 7 or more "
          f"of 9: {'HOLDS' if rule['in_se'] <= -2 and rule['better'] >= 7 else 'DOES NOT HOLD'}")
    print(f"reading 3, against the arm before the repair: {head['mean']:+.4f}, standard error {head['se']:.4f}, "
          f"{head['in_se']:+.2f} standard errors, {head['better']} better and {head['worse']} worse of "
          f"{head['seasons']}; worse by 2 standard errors or more is a failure to explain: "
          f"{'A FAILURE TO EXPLAIN' if head['in_se'] >= 2 else 'not so'}")
    print("\nthe seasons before 2018, which are today's rows and fold files; each arm less today's:")
    early = []
    for label, seasons_ in (("1997-2012", range(1997, 2013)), ("2013-2017", range(2013, 2018))):
        for arm in (BEFORE, REPAIRED):
            got = paired(errors, arm, TODAY, list(seasons_))
            early.append({"seasons": label, "arm": LABEL[arm], "mean change": got["mean"],
                          "largest season": got["by_season"].abs().max()})
    print(pd.DataFrame(early).round(5).to_string(index=False))


def year_over_year() -> None:
    print("\n=== 4. the year-over-year test; below 0 is better ===")
    measures = {"tg": "team-game", "mse": "stint", "calib_side": "stint, each side rescaled"}
    rows = []
    for tag, label in ((BEFORE, "before the repair, as built"), ("matched147b", "before the repair, matched width"),
                       (REPAIRED, "repaired, as built"), (f"matched_{REPAIRED}", "repaired, matched width")):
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
        for part, keep in (("the 16 with predicting ratings of 2018 on", diff.train >= 2018), ("all 56", diff.train > 0)):
            record = {"table": label, "readings": part, "count": int(keep.sum())}
            for column, measure in measures.items():
                season = diff[keep].groupby("held_out")[column].mean()   # two readings of a scored season share its games
                se = season.std(ddof=1) / np.sqrt(len(season))
                record[measure] = diff.loc[keep, column].mean()
                record[f"{measure}, in standard errors"] = season.mean() / se
                record[f"{measure}, better"] = int((diff.loc[keep, column] < 0).sum())
            rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(CSV / "read149_yoy.csv", index=False)
    print(table.round(4).to_string(index=False))
    guard = table[(table.table == "repaired, as built") & (table.readings == "all 56")]
    if len(guard):
        worst = float(guard[[f"{m}, in standard errors" for m in ("team-game", "stint")]].max(axis=1).iloc[0])
        print(f"reading 4, the guard over the 56 readings, as built: the worse of team-game and stint is {worst:+.2f} "
              f"standard errors; not worse than today's by 2: {'HOLDS' if worst < 2 else 'DOES NOT HOLD'}")


def top20(ratings: dict) -> None:
    print("\n=== 5a. 2026: the top 20 of each arm, test tables ===")
    frames = {arm: table[table.season == 2026].set_index("player_id") for arm, table in ratings.items()}
    tops = {arm: set(frame.rating_total.nlargest(20).index) for arm, frame in frames.items()}
    union = sorted(set().union(*tops.values()), key=lambda player: -frames[TODAY].rating_total[player])
    out = pd.DataFrame({"player": frames[TODAY].player_name.reindex(union)})
    out["in top 20, today's"] = [player in tops[TODAY] for player in union]
    for arm in (TODAY, BEFORE, REPAIRED):
        out[f"total, {LABEL[arm]}"] = frames[arm].rating_total.reindex(union)
    for arm in (TODAY, BEFORE, REPAIRED):
        out[f"defense, {LABEL[arm]}"] = frames[arm].rating_def.reindex(union)
    out["offense, today's"] = frames[TODAY].rating_off.reindex(union)
    out["offense, repaired"] = frames[REPAIRED].rating_off.reindex(union)
    for arm in (BEFORE, REPAIRED):
        out[f"in top 20, {LABEL[arm]}"] = [player in tops[arm] for player in union]
    out.to_csv(CSV / "read149_top20_2026.csv", index=False)
    print(out.round(2).to_string(index=False))
    for arm in (BEFORE, REPAIRED):
        came = [frames[arm].player_name[player] for player in tops[arm] - tops[TODAY]]
        left = [frames[TODAY].player_name[player] for player in tops[TODAY] - tops[arm]]
        move = (frames[arm].rating_total - frames[TODAY].rating_total).reindex(union)
        big = [f"{frames[TODAY].player_name[player]} {value:+.2f}" for player, value in move.items()
               if abs(value) >= 0.5]
        print(f"  {LABEL[arm]}: in {came or 'nobody'}, out {left or 'nobody'}, moved 0.5 or more: {big or 'nobody'}")


def moves(ratings: dict) -> None:
    print(f"\n=== 5b. regulars of 2018-2026 ({REGULAR:,} or more defensive possessions): the move on defense ===")
    today = ratings[TODAY]
    today = today[today.season.isin(SEASONS) & (today.poss_def >= REGULAR)].set_index(KEYS)
    frame = today[["player_name", "poss_def", "rating_def", "rating_off"]].copy()
    for arm in (BEFORE, REPAIRED):
        table = ratings[arm].set_index(KEYS).reindex(frame.index)
        frame[f"def_{arm}"] = table.rating_def
        frame[f"move_{arm}"] = table.rating_def - frame.rating_def
        frame[f"offense_move_{arm}"] = table.rating_off - frame.rating_off
    frame["repair"] = frame[f"def_{REPAIRED}"] - frame[f"def_{BEFORE}"]
    inputs = pd.read_parquet(OUT / "wing149" / "inputs.parquet").set_index(KEYS)
    frame = frame.join(inputs[[f"{COVER}_built", f"{COVER}_padded", f"{FORCED}_built", f"{FORCED}_padded"]])
    frame.reset_index().to_csv(CSV / "read149_moves.csv", index=False)
    rows = []
    for label, column in ((f"{LABEL[BEFORE]} less today's", f"move_{BEFORE}"),
                          (f"{LABEL[REPAIRED]} less today's", f"move_{REPAIRED}"),
                          (f"{LABEL[REPAIRED]} less {LABEL[BEFORE]}", "repair")):
        move = frame[column]
        rows.append({"move": label, "regulars": len(move), "mean": move.mean(), "median size": move.abs().median(),
                     "ninetieth percentile": move.abs().quantile(0.9), "largest": move.abs().max(),
                     "0.1 or more": int((move.abs() >= 0.1).sum()), "0.25 or more": int((move.abs() >= 0.25).sum())})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    both = frame[[f"move_{BEFORE}", f"move_{REPAIRED}"]].dropna()
    print(f"the two arms' moves against today's, correlation among the regulars: "
          f"{np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]:+.4f}; the repaired arm's move for each point of the "
          f"arm before's: {np.polyfit(both.iloc[:, 0], both.iloc[:, 1], 1)[0]:.3f}")
    print(f"largest offense move against today's: {LABEL[BEFORE]} {frame[f'offense_move_{BEFORE}'].abs().max():.3f}, "
          f"{LABEL[REPAIRED]} {frame[f'offense_move_{REPAIRED}'].abs().max():.3f}")
    show = ["player_name", "poss_def", "rating_def", f"def_{BEFORE}", f"def_{REPAIRED}", "repair", f"{COVER}_built",
            f"{COVER}_padded", f"{FORCED}_built", f"{FORCED}_padded"]
    names = {"rating_def": "defense today", f"def_{BEFORE}": "before", f"def_{REPAIRED}": "repaired",
             f"{COVER}_built": "cover counted", f"{COVER}_padded": "cover padded", f"{FORCED}_built": "forced counted",
             f"{FORCED}_padded": "forced padded"}
    print("\nthe 12 regulars the repair moves most, any season:")
    print(frame.reindex(frame.repair.abs().sort_values(ascending=False).index).head(12).reset_index()[["season", *show]]
          .rename(columns=names).round(2).to_string(index=False))
    last = frame.xs(2026, level="season")
    for arm in (BEFORE, REPAIRED):
        move = last[f"move_{arm}"].dropna().sort_values()
        names_ = last.player_name
        print(f"\n2026, {LABEL[arm]}: largest rises on defense "
              + ", ".join(f"{names_[player]} {value:+.2f}" for player, value in move.tail(10)[::-1].items()))
        print(f"2026, {LABEL[arm]}: largest falls on defense "
              + ", ".join(f"{names_[player]} {value:+.2f}" for player, value in move.head(10).items()))
    print("\n2026, the 15 regulars who rise most on defense in the repaired arm, and the 10 who fall most:")
    order = last.sort_values(f"move_{REPAIRED}", ascending=False)
    shown = order[["player_name", "rating_def", f"def_{BEFORE}", f"def_{REPAIRED}", f"move_{BEFORE}", f"move_{REPAIRED}",
                   f"{COVER}_padded", f"{FORCED}_padded", "poss_def"]].rename(columns={
                       **names, f"move_{BEFORE}": "move before", f"move_{REPAIRED}": "move repaired"})
    print(shown.head(15).round(2).to_string(index=False))
    print(shown.tail(10).round(2).to_string(index=False))


def main() -> int:
    ok = fold_check()
    ratings = tables()
    small_players(ratings)
    within()
    year_over_year()
    top20(ratings)
    moves(ratings)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
