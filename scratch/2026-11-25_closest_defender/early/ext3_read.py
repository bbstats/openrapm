"""Read-only: the set the lead puts to the owner, the two-point pair plus the offense's missed-games gap, with and without
turnovers, stated on its own from the sums of ext2_read.py (outputs/direct/early/sums4_<tag>).  Every shuffled copy is
shuffled among all of the season's players.

    1. against today's line and beyond the pair, at a tenth, a quarter, a half and the unseen 0.05, 0.15, 0.35
    2. three quarters
    3. weights fitted on even seasons only, scored on odd ones, and the reverse
    4. the weights for 2027 (weights_gap_2027.json) and the gap's weight beside the line's own on share of possessions

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext3_read.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

source = (Path(__file__).parent / "ext2_read.py").read_text(encoding="utf-8").split("final, rows = procedure()")[0]
space: dict = {"__name__": "ext2_functions"}
exec(compile(source, "ext2_read.py", "exec"), space)
f = space
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
PAIR, R, changes, summary, M, POS, NB = f["PAIR"], f["R"], f["changes"], f["summary"], f["M"], f["POS"], f["NB"]
SEASONS, FIT, D, LW = f["SEASONS"], f["FIT"], f["D"], f["LW"]
GAP = PAIR + [f["gapc"]("O")]
GAP_TOV = GAP + [f["inp"]("O", "turnovers_per100")]
SHARES = ("0.10", "0.25", "0.50", "0.05", "0.15", "0.35")
pair_c = changes(R(PAIR), SHARES)
rows = []
for name, cs in (("pair + gap", GAP), ("pair + gap + turnovers", GAP_TOV)):
    real = changes(R(cs), SHARES)
    null = changes([(c, True) for c in cs], SHARES)
    for s in SHARES:
        rows.append(dict(set=name, against="today's line", share=s, **f["summary"](real[s]), shuffled=null[s].mean()))
    for s in SHARES:
        rows.append(dict(set=name, against="the pair", share=s, **f["summary"](real[s] - pair_c[s])))
table = pd.DataFrame(rows)
table.to_csv(D / "ext3_checks.csv", index=False)
print(table.round(4).to_string(index=False))
worst = max(float(np.max(np.abs(changes(R(cs), ("0.75",))["0.75"]))) for cs in (GAP, GAP_TOV))
print(f"\nthree quarters, both sets, 30 seasons: largest change {worst:.1e}")

# ---------------------------------------------------------------- weights fitted on one half, scored on the other
from openrapm import second_prior  # noqa: E402


def half_solve(rated, cols, half):
    parts = [M[(s, y)].scaled(second_prior.season_weight(y, rated, 8.0)) for s in FIT for y in half
             if abs(y - rated) > 1]
    train, at = sum(parts[1:], parts[0]), np.array([POS[k] for k in cols])
    gram = train.Q[np.ix_(at, at)]
    right = train.c[at] - train.Q[np.ix_(at, np.arange(NB))] @ f["LINE_W"][rated]
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
    g = gram * np.outer(scale, scale)
    return np.linalg.solve(g + 1e-4 * np.mean(np.diag(g)) * np.eye(len(at)), right * scale) * scale


ODD, EVEN = [y for y in SEASONS if y % 2], [y for y in SEASONS if not y % 2]
rows = []
for fit_name, fit_on, score in (("even", EVEN, ODD), ("odd", ODD, EVEN)):
    for s in ("0.10", "0.25"):
        change = []
        for y in score:
            sums = M[(s, y)]
            before = f["error"](sums, np.arange(NB), f["LINE_W"][y])
            outs = []
            for cs in (GAP, PAIR):
                at = np.concatenate([np.arange(NB), [POS[k] for k in R(cs)]])
                w = np.concatenate([f["LINE_W"][y], half_solve(y, R(cs), fit_on)])
                outs.append(f["error"](sums, at, w) - before)
            change.append(outs)
        change = np.array(change)
        for against, values in (("today's line", change[:, 0]), ("the pair", change[:, 0] - change[:, 1])):
            rows.append(dict(fitted_on=fit_name, scored_on="odd" if fit_name == "even" else "even", against=against,
                             share=s, **summary(values, score)))
split = pd.DataFrame(rows)
split.to_csv(D / "ext3_split.csv", index=False)
print("\nPair + gap, weights fitted on one half of the seasons, scored on the other")
print(split.round(4).to_string(index=False))

# ---------------------------------------------------------------- the weights for 2027
w = f["solve"](2027, R(GAP))
by = np.array([f["solve"](y, R(GAP))[2] for y in SEASONS])
scale = json.loads((f["OUT"] / "second_prior" / "rd143_line" / "run.json").read_text())["type_scale"]
sd = scale["team_possession_share"][1]
line = LW["2027"]["O:team_possession_share"]
print(f"\n2027 weights: made twos {w[0]:+.4f}, missed twos {w[1]:+.4f}, gap {w[2]:+.4f} per unit of gap "
      f"(30 seasons {by.min():+.3f} to {by.max():+.3f}); the line's weight on share of team possessions "
      f"{line:+.4f} per standard deviation, {sd:.4f}, so {line / sd:+.4f} per unit of share")
for s in (0.10, 0.25):
    g = f["fade"](s)
    print(f"  at {s:.2f} the gap gives back {g * w[2]:.2f} per unit, {g * w[2] / (line / sd):.0%} of what the line "
          f"takes for each unit of share he loses")
(D / "weights_gap_2027.json").write_text(json.dumps(dict(
    columns=[list(c) for c in GAP], early_weights=list(map(float, w)),
    additions={"O": {"twos_made_per100": float(w[0]), "twos_missed_per100": float(w[1])}, "D": {}},
    extras=[dict(kind="gap", side="O", input="gap", tier=None, weight=float(w[2]))], fade_through=0.75,
    line_share_per_unit=line / sd, trained_on="1997-2025, the seasons more than one from 2027"), indent=1))
print("wrote weights_gap_2027.json")
