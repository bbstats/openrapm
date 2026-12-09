"""Read-only: experiment 149's line, `wing149_line` (Box Adj's line on the two matchup inputs with a player of few
matchup possessions padded), against experiment 147's, `wing147_line` (the same inputs as counted), and today's,
`rd143_line`.

1. 1997-2017 have no matchup box scores, so a season's sums must be `wing147_line`'s to the last digits.
2. 2018-2026: every column but the two inputs' must be `wing147_line`'s; the two inputs' own sums differ, and how far
   is printed (the defense end's spread, padded over as counted).
3. The line's own formula error by rated season, 2018-2026, each line less today's and the padded line less the one
   as counted (the screen's reading of a line, not the built rating's: the within-season WOWY test decides).
4. The weights the 2026 line gives the two inputs, padded beside as counted.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/line149_check.py [LINE]

Exits 1 when a sum that must be `wing147_line`'s is more than 1e-9 from it (relative to the largest entry).
"""
import json
import sys

import numpy as np

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
SEASONS = list(range(1997, 2027))
LATE = list(range(2018, 2027))
LIST = "context_types_no_age_team_zones_defence_only_matchups_centred"
F = rating_line.FITTED_PARTS
TOLERANCE = 1e-9
HALF_LIFE, PENALTY = 8.0, 1e-4


def load(directory, season):
    with np.load(directory / f"sums_{season}.npz") as data:
        return rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))


def gap(a, b, keep) -> float:
    q = np.max(np.abs(a.Q[np.ix_(keep, keep)] - b.Q[np.ix_(keep, keep)])) / np.max(np.abs(b.Q[np.ix_(keep, keep)]))
    c = np.max(np.abs(a.c[keep] - b.c[keep])) / np.max(np.abs(b.c[keep]))
    return float(max(q, c, abs(a.yy - b.yy) / b.yy, abs(a.sw - b.sw) / b.sw))


def own_errors(sums: dict, columns: np.ndarray) -> np.ndarray:
    """Each rated season's error of the line fitted on the seasons more than one from it, faded as the build fades."""
    out = []
    for rated in SEASONS:
        parts = [sums[s].scaled(second_prior.season_weight(s, rated, HALF_LIFE)) for s in SEASONS if abs(s - rated) > 1]
        total = sum(parts[1:], parts[0])
        out.append(sums[rated].error(rating_line._solve(total, columns, PENALTY)))
    return np.array(out)


def main() -> int:
    out = resolve(load_config(), "outputs") / "second_prior"
    names = second_prior.INPUT_SETS[LIST]
    k = len(names)
    line = sys.argv[1] if len(sys.argv) > 1 else "wing149_line"
    run = json.loads((out / line / "run.json").read_text())
    assert run["inputs"] == names, "the line's run.json names other inputs"
    assert run["seasons"] == SEASONS, run["seasons"]
    new_o = np.array([F + names.index(n) for n in second_prior.MATCHUP_DEFENCE])
    new_d = new_o + k
    every = np.arange(F + 2 * k)
    shared = np.array([i for i in every if i not in set(new_o) | set(new_d)])
    padded = {s: load(out / line, s) for s in SEASONS}
    counted = {s: load(out / "wing147_line", s) for s in SEASONS}
    today = {s: load(out / "rd143_line", s) for s in SEASONS}
    before = max(gap(padded[s], counted[s], every) for s in SEASONS if s < 2018)
    late = max(gap(padded[s], counted[s], shared) for s in LATE)
    print(f"{line} against wing147_line, largest relative gap: every sum of 1997-2017 {before:.1e}; every "
          f"column but the two inputs' over 2018-2026 {late:.1e}")
    print("the two inputs' own sums on the defense end, padded over as counted, by season (the spread each has among "
          "the folds' players, by possessions played):")
    for name, position in zip(second_prior.MATCHUP_DEFENCE, new_d):
        ratios = [padded[s].Q[position, position] / counted[s].Q[position, position] for s in LATE]
        print(f"  {name}: " + ", ".join(f"{s} {r:.3f}" for s, r in zip(LATE, ratios)))
    for name, position in zip(second_prior.MATCHUP_DEFENCE, new_o):
        largest = max(float(np.max(np.abs(padded[s].Q[position, :]))) for s in SEASONS)
        print(f"  {name}, offense end: largest entry {largest:.1e} (the line reads 0 there)")
    seasons = np.array(SEASONS)
    keep = seasons >= 2018
    errors = {"padded": own_errors(padded, every), "as counted": own_errors(counted, every)}
    base = own_errors(today, np.arange(today[2026].Q.shape[0]))
    print("\nthe line's own formula error by rated season, 2018-2026; below 0 is better")
    for label, change in (("padded less today's line", errors["padded"] - base),
                          ("as counted less today's line", errors["as counted"] - base),
                          ("padded less as counted", errors["padded"] - errors["as counted"])):
        part = change[keep]
        se = part.std(ddof=1) / np.sqrt(len(part))
        print(f"  {label}: {part.mean():+.4f}, standard error {se:.4f}, {part.mean() / se:+.2f} standard errors, "
              f"{int((part < 0).sum())} of {len(part)} better")
        print("    " + ", ".join(f"{s} {c:+.3f}" for s, c in zip(seasons[keep], part)))
    for label, sums in (("padded", padded), ("as counted", counted)):
        parts = [sums[s].scaled(second_prior.season_weight(s, 2026, HALF_LIFE)) for s in SEASONS if abs(s - 2026) > 1]
        weights = rating_line._solve(sum(parts[1:], parts[0]), every, PENALTY)
        print(f"  2026's weights on the defense end, {label}, raw sign (points allowed): "
              + ", ".join(f"{name} {weights[position]:+.4f}"
                          for name, position in zip(second_prior.MATCHUP_DEFENCE, new_d)))
    failed = before > TOLERANCE or late > TOLERANCE
    if failed:
        print("FAILS: a sum that the padding cannot touch is not experiment 147's")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
