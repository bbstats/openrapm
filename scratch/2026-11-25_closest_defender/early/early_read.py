"""Read-only: Box Adj's weights by how much of the season has been played, read from saved sums (notes/DECISIONS.md,
"Box Adj's weights by how much of the season has been played: the design and its rule", registered 2026-11-30 before
any result).

Today's line keeps its weights, fitted for each rated season on the random three-quarter folds of the seasons more than
one away, faded at half-life 8 (outputs/direct/looks/sums, whose today's columns give back `rd143_line`'s own sums).
Beside it an early column for an input is that input, as the line reads it, times g(s) = 1 - s / 0.75 below three
quarters of a season and 0 from there on, s the share of the regular season the fold's games hold (its
`season_share`).  Every column of the line is a straight line in its own input, so an early column's sums are the
input's own column's scaled by g (early_sums.py).  One weight per early column for every share, fitted on the other
seasons' held season-so-far folds at a tenth, a quarter and a half together, the seasons more than one from the rated
one, each counted 0.5 ** (distance / 8), the line's penalty 0.0001 on columns scaled to one standard deviation, the
line's own weights held.

    1. the offense's made twos alone, beside its shuffled copy; then forward steps over the 25 other own-box inputs on
       both ends: each candidate added to the set so far, beside its shuffled copy added instead; it passes when the
       test is better at a tenth and at a quarter in each era and better than the shuffled copy over the 30 seasons at
       both; the passing candidate with the largest gain at a tenth plus a quarter is added, and the step repeats until
       none passes
    2. check 1: the final set at a tenth, a quarter and a half against today's line, beside its shuffled copies
    3. check 2: the same weights scored at 0.15 and 0.35, shares the fit never saw
    4. check 3: at three quarters (fold set early_cut75_held) and on the random three-quarter folds
    5. the weights, beside the line's own, and the weights for 2027 that rate_2027.py applies

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/early_read.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
FIT = {"0.10": "looks_cut10_held", "0.25": "looks_cut25_held", "0.50": "looks_cut50_held"}
UNSEEN = {"0.15": "early_cut15_held", "0.35": "early_cut35_held"}
THREE_QUARTERS = {"0.75": "early_cut75_held"}
FULL = 0.75
HALF_LIFE = 8.0
PENALTY = 1e-4
FIRST = ("O", "twos_made_per100")
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
LOOKS = OUT / "direct" / "looks"


def fade(share: float) -> float:
    return max(0.0, 1.0 - float(share) / FULL)


def load(directory: Path, seasons=SEASONS) -> dict:
    out = {}
    for season in seasons:
        with np.load(directory / f"season_{season}.npz") as data:
            sums = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
            share = float(data["season_share"]) if "season_share" in data else 1.0
        out[season] = (sums, share)
    return out


meta = json.loads((D / "names.json").read_text())
AT = {n: i for i, n in enumerate(meta["names"])}
OWN_BOX = meta["own_box"]
BASE = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
BASE_AT = np.array([AT[n] for n in BASE])
NB = len(BASE)

# ---------------------------------------------------------------- today's line, from the random three-quarter folds
looks_meta = json.loads((LOOKS / "names.json").read_text())
looks_at = np.array([{n: i for i, n in enumerate(looks_meta["names"])}[n] for n in BASE])
random = {y: s for y, (s, _) in load(LOOKS / "sums").items()}


def line_weights(rated: int, exclude: int = 1) -> np.ndarray:
    parts = [random[y].scaled(second_prior.season_weight(y, rated, HALF_LIFE)) for y in SEASONS
             if abs(y - rated) > exclude]
    return rating_line._solve(sum(parts[1:], parts[0]), looks_at, PENALTY)


LINE_W = {y: line_weights(y) for y in SEASONS}
date = {share: load(D / f"sums_{tag}") for share, tag in {**FIT, **UNSEEN, **THREE_QUARTERS}.items()
        if (D / f"sums_{tag}" / "season_2026.npz").exists()}


def column(side: str, name: str, shuffled: bool = False) -> int:
    return AT[f"{side}:{'shuffled_' if shuffled else ''}{name}"]


def augmented(sums: rating_line.RatingSums, g: float, early: list) -> rating_line.RatingSums:
    """The sums over [today's line, the early columns]: each early column the input's column times g."""
    transform = np.zeros((sums.Q.shape[0], NB + len(early)))
    transform[BASE_AT, np.arange(NB)] = 1.0
    for k, at in enumerate(early):
        transform[at, NB + k] = g
    return rating_line.RatingSums(Q=transform.T @ sums.Q @ transform, c=transform.T @ sums.c, yy=sums.yy, sw=sums.sw)


def error(sums: rating_line.RatingSums, w: np.ndarray) -> float:
    return float((sums.yy - 2.0 * w @ sums.c + w @ sums.Q @ w) / sums.sw)


def solve_early(train: rating_line.RatingSums, w_line: np.ndarray) -> np.ndarray:
    """The early columns' weights with the line's held (held_read.solve_free)."""
    gram = train.Q[NB:, NB:]
    right = train.c[NB:] - train.Q[NB:, :NB] @ w_line
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
    g = gram * np.outer(scale, scale)
    return np.linalg.solve(g + PENALTY * np.mean(np.diag(g)) * np.eye(len(right)), right * scale) * scale


def fit_weights(early: list, rated: int, w_line: np.ndarray, exclude: int = 1) -> np.ndarray:
    parts = []
    for share in FIT:
        for y in SEASONS:
            if abs(y - rated) > exclude:
                sums, s = date[share][y]
                parts.append(augmented(sums, fade(s), early).scaled(second_prior.season_weight(y, rated, HALF_LIFE)))
    return solve_early(sum(parts[1:], parts[0]), w_line)


def changes(early: list, shares) -> tuple[dict, dict]:
    """({share: per-season change against today's line}, {rated season: weights}) for the early set."""
    weights = {y: fit_weights(early, y, LINE_W[y]) for y in SEASONS} if early else {y: np.zeros(0) for y in SEASONS}
    out = {}
    for share in shares:
        row = []
        for y in SEASONS:
            sums, s = date[share][y]
            before = error(augmented(sums, fade(s), []), LINE_W[y])
            row.append(error(augmented(sums, fade(s), early), np.concatenate([LINE_W[y], weights[y]])) - before)
        out[share] = np.array(row)
    return out, weights


def summary(change) -> dict:
    change = np.asarray(change)
    seasons = np.array(SEASONS)
    se = change.std(ddof=1) / np.sqrt(len(change))
    out = {"change": change.mean(), "se": se, "z": change.mean() / se if se > 0 else 0.0,
           "better of 30": int((change < 0).sum())}
    for era, first, last in ERAS:
        out[era] = change[(seasons >= first) & (seasons <= last)].mean()
    return out


def label(item) -> str:
    return f"{'offense' if item[0] == 'O' else 'defense'}: {item[1]}"


# ---------------------------------------------------------------- the checks every fold set passes
for share, tag in FIT.items():
    held = OUT / "direct" / "looks_held" / f"sums_{tag}"
    held_meta = json.loads((OUT / "direct" / "looks_held" / "names.json").read_text())
    held_at = np.array([{n: i for i, n in enumerate(held_meta["names"])}[n] for n in BASE])
    gap = 0.0
    for y in SEASONS:
        with np.load(held / f"season_{y}.npz") as data:
            q = data["Q"][np.ix_(held_at, held_at)]
            mine = date[share][y][0].Q[np.ix_(BASE_AT, BASE_AT)]
            gap = max(gap, float(np.max(np.abs(q - mine)) / np.max(np.abs(q))))
    print(f"{tag}: today's columns against the screen's sums of the same folds, largest relative gap {gap:.1e}")
    assert gap < 1e-9
print("shares the folds hold, least and most over 30 seasons: " + "; ".join(
    f"{share} {min(s for _, s in date[share].values()):.4f} to {max(s for _, s in date[share].values()):.4f}"
    for share in date))

# ---------------------------------------------------------------- 1. forward steps
rows = []


def add_row(step, set_so_far, item, real, null):
    for share in FIT:
        r, n = summary(real[share]), summary(null[share])
        rows.append(dict(step=step, set_before=" + ".join(label(i) for i in set_so_far) or "today's line",
                         candidate=label(item), share=share, **r, shuffled=n["change"], shuffled_z=n["z"]))


chosen = []
base_change = {share: np.zeros(len(SEASONS)) for share in FIT}
step = 0
candidates = [FIRST] + [(side, n) for side in ("O", "D") for n in OWN_BOX if (side, n) != FIRST]
while True:
    step += 1
    pool = [FIRST] if step == 1 else [c for c in candidates if c not in chosen]
    verdicts = []
    for item in pool:
        early = [column(*i) for i in chosen] + [column(*item)]
        null_early = [column(*i) for i in chosen] + [column(*item, shuffled=True)]
        real, _ = changes(early, FIT)
        null, _ = changes(null_early, FIT)
        real = {share: real[share] - base_change[share] for share in FIT}
        null = {share: null[share] - base_change[share] for share in FIT}
        add_row(step, chosen, item, real, null)
        passes = all(summary(real[share])[era] < 0 for share in ("0.10", "0.25") for era, _, _ in ERAS) and all(
            real[share].mean() < null[share].mean() for share in ("0.10", "0.25"))
        rows[-1]["passes"] = rows[-2]["passes"] = rows[-3]["passes"] = passes
        verdicts.append((passes, real["0.10"].mean() + real["0.25"].mean(), item))
        print(f"step {step}: {label(item):<36} tenth {real['0.10'].mean():+.4f} quarter {real['0.25'].mean():+.4f} "
              f"half {real['0.50'].mean():+.4f}  passes {passes}", flush=True)
    passing = sorted((gain, item) for ok, gain, item in verdicts if ok)
    if not passing:
        break
    chosen.append(passing[0][1])
    base_change, _ = changes([column(*i) for i in chosen], FIT)
    print(f"  added {label(passing[0][1])}", flush=True)
    if step > 1 and len(chosen) == 1 + len(candidates) - 1:
        break
steps = pd.DataFrame(rows)
steps.to_csv(D / "steps.csv", index=False)
print("\nEvery candidate's row; change against the set before it, below 0 better")
print(steps.round(4).to_string(index=False))
if not chosen:
    print("\nThe made twos do not pass: no early column is added.")
    chosen = [FIRST]
final = [column(*i) for i in chosen]
final_null = [column(*i, shuffled=True) for i in chosen]
print("\nfinal set: " + ", ".join(label(i) for i in chosen))

# ---------------------------------------------------------------- 2-4. checks 1, 2 and 3


def check_rows(early, null_early, shares, name):
    real, weights = changes(early, shares)
    null, _ = changes(null_early, shares)
    out = []
    for share in shares:
        r, n = summary(real[share]), summary(null[share])
        out.append(dict(set=name, share=share, **r, shuffled=n["change"], shuffled_z=n["z"],
                        shuffled_better=n["better of 30"]))
    return out, real, weights


table, per_season = [], {}
for name, early, null_early in (("made twos alone", [column(*FIRST)], [column(*FIRST, shuffled=True)]),
                                ("final set", final, final_null)):
    shares = [s for s in (*FIT, *UNSEEN, *THREE_QUARTERS) if s in date]
    got, real, weights = check_rows(early, null_early, shares, name)
    table += got
    per_season[name] = (real, weights)
checks = pd.DataFrame(table)
checks.to_csv(D / "checks.csv", index=False)
print("\nChecks 1 to 3: change against today's line, below 0 better")
print(checks.round(4).to_string(index=False))
pd.DataFrame({f"{name} {share}": real[share] for name, (real, _) in per_season.items() for share in real},
             index=SEASONS).to_csv(D / "per_season.csv")

if "0.75" in date:
    real, _ = per_season["final set"]
    print(f"\nthree quarters: largest change over 30 seasons {np.max(np.abs(real['0.75'])):.1e}; the fade there "
          f"{max(fade(s) for _, s in date['0.75'].values()):.1e} at most; shares "
          f"{min(s for _, s in date['0.75'].values()):.4f} to {max(s for _, s in date['0.75'].values()):.4f}")
# the random three-quarter folds: s = 1, so every early column is 0 there
worst = 0.0
for y in SEASONS:
    w = per_season["final set"][1][y]
    sums = random[y]
    transform = np.zeros((sums.Q.shape[0], NB + len(final)))
    transform[looks_at, np.arange(NB)] = 1.0
    for k, i in enumerate(chosen):
        transform[{n: j for j, n in enumerate(looks_meta["names"])}[f"{i[0]}:{i[1]}"], NB + k] = fade(1.0)
    aug = rating_line.RatingSums(Q=transform.T @ sums.Q @ transform, c=transform.T @ sums.c, yy=sums.yy, sw=sums.sw)
    worst = max(worst, abs(error(aug, np.concatenate([LINE_W[y], w])) - error(aug, np.concatenate(
        [LINE_W[y], np.zeros(len(w))]))))
print(f"the random three-quarter folds, the line's own (s = 1, fade {fade(1.0)}): largest change {worst:.1e}")

# ---------------------------------------------------------------- 5. the weights beside the line's own
w27_line = line_weights(2027, exclude=0)
w27_early = fit_weights(final, 2027, w27_line)
w27_early_with_2026 = fit_weights(final, 2027, w27_line, exclude=0)
rows = []
for k, item in enumerate(chosen):
    j = BASE.index(f"{item[0]}:{item[1]}")
    by_season = np.array([per_season["final set"][1][y][k] for y in SEASONS])
    line_by_season = np.array([LINE_W[y][j] for y in SEASONS])
    ratio = by_season / line_by_season
    row = dict(column=label(item), line_weight_2027=w27_line[j], early_weight_2027=w27_early[k],
               early_weight_2027_with_2026=w27_early_with_2026[k],
               early_weight_range=f"{by_season.min():+.3f} to {by_season.max():+.3f}",
               seasons_early_below_0=int((by_season < 0).sum()))
    for s in (0.10, 0.25, 0.50, 0.75):
        row[f"counts at {s:.2f}, 2027"] = (w27_line[j] + fade(s) * w27_early[k]) / w27_line[j]
        row[f"counts at {s:.2f}, median of 30"] = float(np.median(1.0 + fade(s) * ratio))
    rows.append(row)
described = pd.DataFrame(rows)
described.to_csv(D / "weights.csv", index=False)
print("\nThe weights: the line's own and the early column's, per unit of the input as the line reads it; "
      "'counts at' is the input's whole weight at that share over the line's own")
print(described.round(3).T.to_string())
(D / "weights_2027.json").write_text(json.dumps(dict(
    inputs=[list(i) for i in chosen], early_weights=list(map(float, w27_early)),
    line_weights={f"{i[0]}:{i[1]}": float(w27_line[BASE.index(f'{i[0]}:{i[1]}')]) for i in chosen},
    line_2027_box_prior={"O": float(w27_line[BASE.index("O:box_prior")]),
                         "D": float(w27_line[BASE.index("D:box_prior")])},
    fade_through=FULL, half_life=HALF_LIFE, trained_on="1997-2025, the seasons more than one from 2027"), indent=1))
print(f"\n2027's line from the sums (every finished season, as the product rates 2027): offense box_prior "
      f"{w27_line[BASE.index('O:box_prior')]:+.3f}, twos_made_per100 {w27_line[BASE.index('O:twos_made_per100')]:+.3f};"
      f" defense box_prior {w27_line[BASE.index('D:box_prior')]:+.3f}")
