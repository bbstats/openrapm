"""Read-only: experiment 147's line, `wing147_line`, against the screen that chose its two inputs and against today's
line, `rd143_line` (after scratch/2026-11-19_box_adj_reads/line143_check.py).

1. 2018-2026: the line's sums (outputs/second_prior/wing147_line/sums_<season>.npz) must be the screen's
   (outputs/direct/wing_defense_results) over the same columns: today's 58 inputs an end, then how much more his own
   man creates than the average attacker he faced (the screen's "assignment") and the turnovers forced on his own
   man.  The screen filled both ends; the line reads 0 on the offense end, so those two columns are set to 0 there.
2. 1997-2017: no matchup box scores, so the line's sums must be today's line's with the four new columns at 0.
3. The line's own formula error against today's line, paired by rated season, by era and over 2018-2026: the screen
   read -0.085 over 2018-2026, 3.0 standard errors, 7 of 9 seasons better, and -0.026 over the 30.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/line147_check.py

Exits 1 when a season's sums are more than 1e-9 from what they must be (relative to the largest entry).
"""
import json
import sys

import numpy as np

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
SEASONS = list(range(1997, 2027))
SCREENED = list(range(2018, 2027))
LIST = "context_types_no_age_team_zones_defence_only_matchups_centred"
TODAY = "context_types_no_age_team_zones_defence_only_centred"
SCREEN_NAME = {second_prior.GUARDED_OVER_FACED: "assignment"}        # the screen's name for it
F = rating_line.FITTED_PARTS
TOLERANCE = 1e-9
HALF_LIFE, PENALTY = 8.0, 1e-4


def load(directory, season):
    with np.load(directory / f"sums_{season}.npz") as data:
        return rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))


def relative_gap(sums, expected_q, expected_c) -> float:
    return max(np.max(np.abs(sums.Q - expected_q)) / np.max(np.abs(expected_q)),
               np.max(np.abs(sums.c - expected_c)) / np.max(np.abs(expected_c)))


def main() -> int:
    out = resolve(load_config(), "outputs")
    names, today_names = second_prior.INPUT_SETS[LIST], second_prior.INPUT_SETS[TODAY]
    k = len(names)
    run = json.loads((out / "second_prior" / "wing147_line" / "run.json").read_text())
    assert run["inputs"] == names, "the line's run.json names other inputs"
    meta = json.loads((out / "direct" / "wing_defense_results" / "names.json").read_text())
    at = {name: i for i, name in enumerate(meta["names"])}
    listed = [SCREEN_NAME.get(n, n) for n in names]
    screen_columns = ["O:fitted", "D:fitted", *[f"O:{n}" for n in listed], *[f"D:{n}" for n in listed]]
    idx = np.array([at[name] for name in screen_columns])
    new_o = np.array([F + names.index(n) for n in second_prior.MATCHUP_DEFENCE])          # the offense end's two
    new_d = new_o + k
    shared = np.array([i for i in range(F + 2 * k) if i not in set(new_o) | set(new_d)])   # today's columns
    assert len(shared) == F + 2 * len(today_names)
    line, today = {}, {}
    worst_screen = worst_today = worst_before = 0.0
    for season in SEASONS:
        line[season] = load(out / "second_prior" / "wing147_line", season)
        today[season] = load(out / "second_prior" / "rd143_line", season)
        assert line[season].Q.shape == (F + 2 * k, F + 2 * k)
        # today's columns of the new line against today's line, every season
        gap = relative_gap(rating_line.RatingSums(Q=line[season].Q[np.ix_(shared, shared)], c=line[season].c[shared],
                                                  yy=line[season].yy, sw=line[season].sw), today[season].Q,
                           today[season].c)
        gap = max(gap, abs(line[season].yy - today[season].yy) / today[season].yy,
                  abs(line[season].sw - today[season].sw) / today[season].sw)
        worst_today = max(worst_today, gap)
        if season in SCREENED:
            with np.load(out / "direct" / "wing_defense_results" / f"season_{season}.npz") as data:
                expected_q, expected_c = data["Q"][np.ix_(idx, idx)].copy(), data["c"][idx].copy()
            expected_q[new_o, :], expected_q[:, new_o], expected_c[new_o] = 0.0, 0.0, 0.0
            worst_screen = max(worst_screen, relative_gap(line[season], expected_q, expected_c))
        else:
            new = np.concatenate([new_o, new_d])
            worst_before = max(worst_before, float(np.max(np.abs(line[season].Q[new, :]))),
                               float(np.max(np.abs(line[season].c[new]))))
    print(f"wing147_line's sums, largest relative gap: against the screen's over 2018-2026 {worst_screen:.1e}; "
          f"today's columns against rd143_line's over the 30 seasons {worst_today:.1e}; "
          f"the largest entry of the four new columns before 2018 {worst_before:.1e}")
    change = []
    for rated in SEASONS:
        errors = []
        for sums in (line, today):
            parts = [sums[s].scaled(second_prior.season_weight(s, rated, HALF_LIFE))
                     for s in SEASONS if abs(s - rated) > 1]
            total = sum(parts[1:], parts[0])
            errors.append(sums[rated].error(rating_line._solve(total, np.arange(total.Q.shape[0]), PENALTY)))
        change.append(errors[0] - errors[1])
    change, seasons = np.array(change), np.array(SEASONS)
    print("the line's own formula error less today's line's, by rated season; below 0 is better")
    for label, keep in (("1997-2006", seasons <= 2006), ("2007-2016", (seasons >= 2007) & (seasons <= 2016)),
                        ("2017-2026", seasons >= 2017), ("2018-2026", seasons >= 2018), ("all 30", seasons > 0)):
        part = change[keep]
        print(f"  {label}: {part.mean():+.4f}, {part.mean() / (part.std(ddof=1) / np.sqrt(len(part))):+.2f} standard "
              f"errors, {int((part < 0).sum())} of {len(part)} better")
    print("  by season 2017-2026: " + ", ".join(f"{s} {c:+.3f}" for s, c in zip(seasons[-10:], change[-10:])))
    # the weights the 2026 line gives the two, defense end (the seasons more than one from 2026)
    parts = [line[s].scaled(second_prior.season_weight(s, 2026, HALF_LIFE)) for s in SEASONS if abs(s - 2026) > 1]
    weights = rating_line._solve(sum(parts[1:], parts[0]), np.arange(F + 2 * k), PENALTY)
    for name, position in zip(second_prior.MATCHUP_DEFENCE, new_d):
        print(f"  2026's weight on {name}, defense end (raw sign, points allowed): {weights[position]:+.4f}; "
              f"offense end {weights[position - k]:+.4f}")
    failed = max(worst_screen, worst_today) > TOLERANCE or worst_before > 1e-12
    if failed:
        print("FAILS: the line's sums are not the screen's or today's")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
