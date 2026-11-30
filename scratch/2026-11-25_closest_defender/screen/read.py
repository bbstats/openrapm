"""Read-only: the shot looks on the within-season test, from screen.py's sums (the owner, 2026-11-30, through the
question tool).  Every line is solved for each rated season on the seasons more than one from it, each counted
second_prior.season_weight(other, rated, 8), at rating_line._solve's penalty 0.0001, and scored on the rated season's
own sums: today's line `rd143_line` against today's line plus a candidate, paired by season.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/read.py [--date looks_cut25]

Writes outputs/direct/looks/read_add_one.csv, read_lists.csv, read_steps.csv, read_tiers.csv, read_seasons.csv (with
--date, the same names with the tag in them).
"""
import argparse
import json
import os
import sys

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 50)
SEASONS = list(range(1997, 2027))
ERAS_A = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
ERAS_B = (("2014-2016", 2014, 2016), ("2017-2026", 2017, 2026))
HALF_LIFE = 8.0
PENALTY = 1e-4
A_CANDS = ["a_loc", "a_clock", "a_surprise", "c_loc", "c_clock", "c_surprise"]
B_CANDS = ["b_dt", "b_surprise", "cb_dt", "cb_surprise"]


class Sums:
    def __init__(self, directory, seasons):
        self.sums = {}
        for season in seasons:
            with np.load(directory / f"season_{season}.npz") as data:
                self.sums[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]),
                                                           sw=float(data["sw"]))


class Screen:
    def __init__(self, date: str, b_seasons: list, train_on_date: bool = False):
        cfg = load_config()
        self.dir = resolve(cfg, "outputs") / "direct" / "looks"
        self.meta = json.loads((self.dir / "names.json").read_text())
        self.at = {name: i for i, name in enumerate(self.meta["names"])}
        self.train_sums = Sums(self.dir / (f"sums_{date}" if train_on_date else "sums"), SEASONS).sums
        self.score_sums = Sums(self.dir / (f"sums_{date}" if date else "sums"), SEASONS).sums
        self.b_seasons = b_seasons
        self.train, self.train_b = {}, {}
        for rated in SEASONS:
            self.train[rated] = self._total([s for s in SEASONS if abs(s - rated) > 1], rated)
            self.train_b[rated] = self._total([s for s in b_seasons if abs(s - rated) > 1], rated)

    def _total(self, seasons, rated):
        parts = [self.train_sums[s].scaled(second_prior.season_weight(s, rated, HALF_LIFE)) for s in seasons]
        return sum(parts[1:], parts[0])

    def errors(self, columns, seasons=SEASONS, b=False, weights_from=None) -> np.ndarray:
        """Each rated season's error with the line on `columns`; with `weights_from`, the weights are solved on those
        columns and applied to `columns` (the same length, in order): a candidate fitted whole, applied to one tier."""
        at = np.array([self.at[c] for c in columns])
        solve_at = at if weights_from is None else np.array([self.at[c] for c in weights_from])
        out = []
        for rated in seasons:
            train = self.train_b[rated] if b else self.train[rated]
            w = rating_line._solve(train, solve_at, PENALTY)
            s = self.score_sums[rated]
            out.append((s.yy - 2.0 * w @ s.c[at] + w @ s.Q[np.ix_(at, at)] @ w) / s.sw)
        return np.array(out)


def summary(change: np.ndarray, seasons, eras) -> dict:
    seasons = np.asarray(seasons)
    out = {"all": change.mean(),
           "se": change.std(ddof=1) / np.sqrt(len(change)),
           "z": change.mean() / (change.std(ddof=1) / np.sqrt(len(change))),
           "better": int((change < 0).sum()), "of": len(change)}
    for era, first, last in eras:
        part = change[(seasons >= first) & (seasons <= last)]
        out[era] = part.mean() if len(part) else np.nan
        out[f"z {era}"] = part.mean() / (part.std(ddof=1) / np.sqrt(len(part))) if len(part) > 2 else np.nan
    return out


def passes(real: dict, null: dict, eras) -> bool:
    """The owner's rule: better in every era, and a gain larger than the shuffled copy's."""
    return all(real[e] < 0 for e, _, _ in eras) and real["all"] < min(null["all"], 0.0)


def both(names):
    return [*[f"O:{n}" for n in names], *[f"D:{n}" for n in names]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="")
    parser.add_argument("--train-on-date", action="store_true", help="fit the line on the other seasons' date folds too")
    parser.add_argument("--b-seasons", default="2014,2015,2016,2017,2019,2024,2025,2026")
    args = parser.parse_args()
    b_seasons = [int(s) for s in args.b_seasons.split(",")]
    s = Screen(args.date, b_seasons, args.train_on_date)
    suffix = (f"_{args.date}" if args.date else "") + ("_dateline" if args.train_on_date else "")
    base = ["O:fitted", "D:fitted", *both(s.meta["today"])]
    base_all = s.errors(base)
    base_b = s.errors(base, b_seasons, b=True)
    print(f"scored on {'date folds ' + args.date if args.date else 'the random folds'}; today's line, "
          f"{len(s.meta['today'])} inputs an end: mean error {base_all.mean():.4f} over 30 seasons")
    print(f"B seasons {b_seasons}\n")
    seasons_table = pd.DataFrame({"season": SEASONS, "today": base_all})

    # ---------------------------------------------------------------- one at a time, each end, beside its shuffled copy
    rows = []
    for name in [*A_CANDS, *B_CANDS]:
        is_b = name in B_CANDS
        seasons, eras, ref = (b_seasons, ERAS_B, base_b) if is_b else (SEASONS, ERAS_A, base_all)
        for end in ("O", "D"):
            err = s.errors([*base, f"{end}:{name}"], seasons, b=is_b)
            real = summary(err - ref, seasons, eras)
            null = summary(s.errors([*base, f"{end}:shuffled_{name}"], seasons, b=is_b) - ref, seasons, eras)
            rows.append(dict(end="offense" if end == "O" else "defense", candidate=name,
                             **{k: real[k] for k in real}, shuffled=null["all"], shuffled_z=null["z"],
                             passes=passes(real, null, eras)))
            if not is_b:
                seasons_table[f"{end}:{name}"] = err
    add_one = pd.DataFrame(rows)
    add_one.to_csv(s.dir / f"read_add_one{suffix}.csv", index=False)
    print("Each candidate added alone to today's line on one end, minus today's line; below 0 is better")
    print(add_one.round(4).to_string(index=False))

    # ---------------------------------------------------------------- the control: raw makes, no look
    rows = []
    checks = [("raw makes per attempt, alone", [], ["a_raw"], False),
              ("raw makes per 100, alone", [], ["c_raw"], False),
              ("the surprise per attempt beside raw makes per attempt", ["a_raw"], ["a_surprise"], False),
              ("the surprise per 100 beside raw makes per 100", ["c_raw"], ["c_surprise"], False),
              ("the three looks per 100 beside raw makes per 100", ["c_raw"], A_CANDS[3:], False),
              ("the fuller surprise per attempt beside raw makes per attempt", ["a_raw"], ["b_surprise"], True),
              ("the fuller surprise per 100 beside raw makes per 100", ["c_raw"], ["cb_surprise"], True)]
    for label, given, added, is_b in checks:
        seasons, eras = (b_seasons, ERAS_B) if is_b else (SEASONS, ERAS_A)
        start = [*base, *[f"O:{n}" for n in given]]
        ref = s.errors(start, seasons, b=is_b)
        real = summary(s.errors([*start, *[f"O:{n}" for n in added]], seasons, b=is_b) - ref, seasons, eras)
        null = summary(s.errors([*start, *[f"O:shuffled_{n}" for n in added]], seasons, b=is_b) - ref, seasons, eras)
        rows.append(dict(check=label, **real, shuffled=null["all"], shuffled_z=null["z"],
                         passes=passes(real, null, eras)))
    control = pd.DataFrame(rows)
    control.to_csv(s.dir / f"read_control{suffix}.csv", index=False)
    print("\nThe control, on offense: raw makes with no look, then each look beside it (minus the line before it)")
    print(control.round(4).to_string(index=False))

    # ---------------------------------------------------------------- lists
    lists = [("A, three looks per attempt", A_CANDS[:3], False),
             ("A, three looks per 100 possessions", A_CANDS[3:], False),
             ("A, all six", A_CANDS, False),
             ("A per attempt and B per attempt", [*A_CANDS[:3], *B_CANDS[:2]], True),
             ("A per 100 and B per 100", [*A_CANDS[3:], *B_CANDS[2:]], True),
             ("A and B, all ten", [*A_CANDS, *B_CANDS], True),
             ("B alone, all four", B_CANDS, True)]
    rows = []
    for label, names, is_b in lists:
        seasons, eras, ref = (b_seasons, ERAS_B, base_b) if is_b else (SEASONS, ERAS_A, base_all)
        for end_label, columns in (("offense", [f"O:{n}" for n in names]), ("both ends", both(names))):
            real = summary(s.errors([*base, *columns], seasons, b=is_b) - ref, seasons, eras)
            null_columns = [f"{c[:2]}shuffled_{c[2:]}" for c in columns]
            null = summary(s.errors([*base, *null_columns], seasons, b=is_b) - ref, seasons, eras)
            rows.append(dict(list=label, end=end_label, **real, shuffled=null["all"], shuffled_z=null["z"],
                             passes=passes(real, null, eras)))
    table = pd.DataFrame(rows)
    table.to_csv(s.dir / f"read_lists{suffix}.csv", index=False)
    print("\nLists added at once, minus today's line")
    print(table.round(4).to_string(index=False))

    # ---------------------------------------------------------------- forward steps: A on 30 seasons, then B on its own
    steps = []
    for stage, pool, seasons, eras, is_b in (("A", A_CANDS, SEASONS, ERAS_A, False),
                                            ("A then B", B_CANDS, b_seasons, ERAS_B, True)):
        current = list(base) if stage == "A" else [*base, *chosen_a]
        current_err = s.errors(current, seasons, b=is_b)
        start_err = current_err
        chosen = []
        while True:
            best = None
            for name in pool:
                for end in ("O", "D"):
                    column = f"{end}:{name}"
                    if column in chosen:
                        continue
                    err = s.errors([*current, column], seasons, b=is_b)
                    real = summary(err - current_err, seasons, eras)
                    null = summary(s.errors([*current, f"{end}:shuffled_{name}"], seasons, b=is_b) - current_err,
                                   seasons, eras)
                    if not passes(real, null, eras):
                        continue
                    if best is None or real["all"] < best[1]["all"]:
                        best = (column, real, err, null)
            if best is None:
                break
            column, real, err, null = best
            chosen.append(column)
            current, current_err = [*current, column], err
            steps.append(dict(stage=stage, step=len(chosen), added=column, **real, shuffled=null["all"],
                              shuffled_z=null["z"], against_start=(err - start_err).mean()))
            print(f"  {stage} step {len(chosen)}: {column} {real['all']:+.4f}, z {real['z']:+.2f}", flush=True)
        if stage == "A":
            chosen_a = list(chosen)
            seasons_table["forward A"] = current_err
    steps = pd.DataFrame(steps)
    steps.to_csv(s.dir / f"read_steps{suffix}.csv", index=False)
    print("\nForward steps, each against the line before it (A on 30 seasons; then B on the B seasons, on top of A's)")
    print(steps.round(4).to_string(index=False) if len(steps) else "none passes")

    # ---------------------------------------------------------------- where the gain lands, by possession tier
    rows = []
    for name in [*A_CANDS, *B_CANDS]:
        is_b = name in B_CANDS
        seasons, eras, ref = (b_seasons, ERAS_B, base_b) if is_b else (SEASONS, ERAS_A, base_all)
        whole = [*base, f"O:{name}"]
        real = summary(s.errors(whole, seasons, b=is_b) - ref, seasons, eras)
        null = summary(s.errors([*base, f"O:shuffled_{name}"], seasons, b=is_b) - ref, seasons, eras)
        rows.append(dict(candidate=name, players="all", reading="offered whole", **real, shuffled=null["all"],
                         shuffled_z=null["z"], passes=passes(real, null, eras)))
        for tier in s.meta["tiers"]:
            # offered for that tier's players alone, its weight fitted on it, beside its copy shuffled in the tier
            alone = summary(s.errors([*base, f"O:{name}@{tier}"], seasons, b=is_b) - ref, seasons, eras)
            null = summary(s.errors([*base, f"O:shuffled_{name}@{tier}"], seasons, b=is_b) - ref, seasons, eras)
            rows.append(dict(candidate=name, players=tier, reading="offered for this tier alone", **alone,
                             shuffled=null["all"], shuffled_z=null["z"], passes=passes(alone, null, eras)))
            # the whole candidate's weights, applied to that tier's players only
            part = summary(s.errors([*base, f"O:{name}@{tier}"], seasons, b=is_b, weights_from=whole) - ref,
                           seasons, eras)
            rows.append(dict(candidate=name, players=tier, reading="whole weights, this tier only", **part))
    tiers = pd.DataFrame(rows)
    tiers.to_csv(s.dir / f"read_tiers{suffix}.csv", index=False)
    print("\nOn offense, by the player's rank in the fold's offensive possessions; 'all' is the candidate added whole; "
          "each tier: the whole candidate's weights applied to that tier's players alone, then the tier offered alone")
    print(tiers.round(4).to_string(index=False))
    seasons_table.to_csv(s.dir / f"read_seasons{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
