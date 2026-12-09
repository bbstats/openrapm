"""Experiment 147's rebuild with the seasons before 2018 solved without the two matchup inputs (`wing147b`; the owner,
2026-12-08: "Both inputs, pre-2018 untouched"): what must hold before its product build, as registered in
notes/DECISIONS.md, "Experiment 147, the rebuild".

1. The rule registered for experiment 147, on check 151's files of the rebuild (read147.py's reading).
2. 2018-2026 against the first build: the lines of 2018 on are the first build's, so the within-season change against
   `rd143` must be within 0.01 of the first build's.
3. The seasons before 2018 against today's ratings, `rd143`'s table: the largest move of a regular of 1,000 or more
   defensive possessions on either end, by season.  Box Adj is today's there; what can still move a season is step 4,
   whose multipliers are fitted on the eight nearest seasons and so read seasons of 2018 on from rated 2013.  So:
   1997-2012 must be today's ratings; 2013-2017 must be today's ratings once step 4 reads the incumbent's folds
   (`<name>_incmult`), which shows that all that is left there is step 4; and with the candidate's own folds no
   regular of 2013-2017 may move 0.1.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/gate147b.py [--name wing147b] [--first wing147] [--ref rd143]

Exits 1 when the rule does not hold, when 2018-2026 is further than 0.01 from the first build, when a regular of
1997-2012 moves 0.005, when one of 1997-2017 moves 0.005 with step 4 on the incumbent's folds, or when one of 2013-2017
moves 0.1.
"""
import argparse
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 200)
SAME = 0.005                  # under this a rating is today's: the tables carry three decimals
LARGEST_STEP_4_MOVE = 0.1     # the owner's "under 0.1 is nothing", for 2013-2017 through step 4
CLOSE_TO_FIRST = 0.01
REGULAR = 1000                # defensive possessions


def moves(new: pd.DataFrame, today: pd.DataFrame) -> tuple:
    """(by season: regulars, the largest move on offense and on defense, the median on defense; every regular's
    row), for the seasons before 2018."""
    keys = ["season", "player_id"]
    table = new.merge(today[keys + ["rating_off", "rating_def"]], on=keys, suffixes=("", "_today"), how="inner")
    table = table[(table.season <= 2017) & (table.poss_def >= REGULAR)]
    table = table.assign(off=(table.rating_off - table.rating_off_today).abs(),
                         deff=(table.rating_def - table.rating_def_today).abs())
    by = table.groupby("season").agg(regulars=("off", "size"), offense=("off", "max"), defense=("deff", "max"),
                                     defense_median=("deff", "median"))
    return by, table


def largest(by: pd.DataFrame, first: int, last: int) -> float:
    part = by.loc[first:last]
    value = float(max(part.offense.max(), part.defense.max()))
    return value if np.isfinite(value) else float("inf")


def by_season(name: str) -> pd.DataFrame:
    seasons = pd.read_csv(f"outputs/csv/wowy_{name}_seasons.csv")
    seasons = seasons[(seasons.stage == "step4") & (seasons.slice == "all")]
    return seasons.pivot(index="season", columns="system", values="error")


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--name", default="wing147b")
    parser.add_argument("--first", default="wing147")
    parser.add_argument("--ref", default="rd143")
    args = parser.parse_args()
    failed = []

    eras = pd.read_csv(f"outputs/csv/wowy_{args.name}_eras.csv")
    eras = eras[(eras.stage == "step4") & (eras.slice == "all")].set_index(["system", "era"])
    error, first_error = by_season(args.name), by_season(args.first)
    change = error[args.name] - error[args.ref]
    first_change = first_error[args.first] - first_error[args.ref]
    late = eras.loc[(args.name, "2017-2026")]
    better = int((change.loc[2018:2026] < 0).sum())
    print("1. the registered rule")
    print(f"   2017-2026 better by 2 standard errors or more: {late.mean_change:+.4f}, {late.z:+.2f}")
    if not late.z <= -2:
        failed.append("2017-2026 is not better by 2 standard errors")
    print(f"   2018-2026 better in 7 or more of its 9 seasons: {better} of 9")
    if better < 7:
        failed.append("2018-2026 is better in fewer than 7 seasons")
    for era in ("1997-2006", "2007-2016"):
        worst = abs(float(eras.loc[(f"noise_{args.ref}", era)].mean_change))
        got = float(eras.loc[(args.name, era)].mean_change)
        print(f"   {era} not worse by more than the noise control's {worst:.4f}: {got:+.4f}")
        if got > worst:
            failed.append(f"{era} is worse by more than the noise control reads")

    print("\n2. the within-season change against today's, the rebuild beside the first build")
    both = pd.DataFrame({"rebuild": change, "first build": first_change})
    both["rebuild less first"] = both.rebuild - both["first build"]
    print(both.round(4).to_string())
    for label, first, last in (("1997-2012", 1997, 2012), ("2013-2017", 2013, 2017), ("2018-2026", 2018, 2026)):
        part = both.loc[first:last]
        print(f"   {label}: rebuild {part.rebuild.mean():+.4f}, first build {part['first build'].mean():+.4f}")
    gap = abs(float(both.loc[2018:2026, "rebuild"].mean() - both.loc[2018:2026, "first build"].mean()))
    if gap > CLOSE_TO_FIRST:
        failed.append(f"2018-2026 is {gap:.4f} from the first build's change")

    print("\n3. the seasons before 2018 against today's ratings: regulars' largest move, by season")
    new = pd.read_parquet(f"outputs/season_ratings_{args.name}.parquet")
    today = pd.read_parquet(f"outputs/season_ratings_{args.ref}.parquet")
    print(f"   player-seasons: {len(new)} in the rebuild, {len(today)} today")
    by, table = moves(new, today)
    print(by.to_string(float_format="%.2e"))
    early, late_early = largest(by, 1997, 2012), largest(by, 2013, 2017)
    print(f"   1997-2012 largest move {early:.2e}; 2013-2017 {late_early:.4f}; moved 0.1 or more: "
          f"{int(((table.off >= 0.1) | (table.deff >= 0.1)).sum())} of {len(table)}; moved 0.05 or more: "
          f"{int(((table.off >= 0.05) | (table.deff >= 0.05)).sum())}")
    if early >= SAME:
        failed.append(f"a regular of 1997-2012 moves {early:.4f}")
    if late_early >= LARGEST_STEP_4_MOVE:
        failed.append(f"a regular of 2013-2017 moves {late_early:.3f} through step 4")

    print(f"\n4. the same with step 4 on the incumbent's folds, {args.name}_incmult: every season before 2018 must be "
          "today's rating")
    arm = pd.read_parquet(f"outputs/season_ratings_{args.name}_incmult.parquet")
    by_arm, _ = moves(arm, today)
    print(by_arm.to_string(float_format="%.2e"))
    whole = largest(by_arm, 1997, 2017)
    print(f"   1997-2017 largest move {whole:.2e}")
    if whole >= SAME:
        failed.append(f"with step 4 on the incumbent's folds a regular of 1997-2017 moves {whole:.4f}")

    # Added 8:33 PM, two minutes after the gate had passed without it: the registered rule also says "Check 63 not
    # worse than a paired z of +2, as built and at matched width".  The z is check 63's own, the team-game error over
    # its 56 readings: +1.54 and +1.91 (notes/DECISIONS.md, the rebuild's result).
    print("\n5. the year-over-year test, team-game error against the incumbent's: not worse than a paired z of +2")
    for tag in (args.name, f"matched{args.name.removeprefix('wing')}"):
        frame = pd.read_parquet(f"outputs/yoy_{tag}.parquet")
        frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
        frame[["system_name", "direction"]] = frame.system.str.split(":", expand=True)
        keys = ["held_out", "direction"]
        diff = (frame[frame.system_name == tag].set_index(keys).tg
                - frame[frame.system_name == "incumbent"].set_index(keys).tg)
        z = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
        late = diff[frame[frame.system_name == tag].set_index(keys).train.astype(int) >= 2018]
        print(f"   {tag}: {diff.mean():+.4f} over {len(diff)} readings, z {z:+.2f}; the {len(late)} readings whose "
              f"predicting ratings are of 2018 on {late.mean():+.4f}, {int((late < 0).sum())} better")
        if not z < 2:
            failed.append(f"check 63 on {tag} is worse by a paired z of {z:+.2f}")

    print("\nGATE PASSES" if not failed else "\nGATE FAILS: " + "; ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
