"""Read-only: the pass registered at the end of notes/DECISIONS.md, "The rest of Box Adj's line offered an early column"
("The next pass, registered before its result"): the two role columns split by how much a player has played, the
missed-games gap, and the final set.

The method is ext_read.py's: today's line held as fitted; an early column is a column times g(s) = 1 - s / 0.75 below
three quarters; its weight fitted on the other seasons' tests at a tenth, a quarter and a half together, seasons more
than one away, faded at half-life 8, the line's penalty.  Sums: outputs/direct/early/sums4_<tag> (early_sums.py
--fourth).  The pass rule: better at a tenth and at a quarter in each era, and better than the shuffled copy over the
30 seasons at both.

    1. each role column split into five tiers by offensive possessions, all five fitted together beside the pair; each
       tier read as the change from dropping it, beside the change from its shuffled copy in its place
    2. the missed-games gap on each end beside the pair: alone, beside the plain role column (and the role column
       beside it), and beside the kept tiers (and each kept tier beside it)
    3. turnovers and teammates' offense on the court, each beside the rest; the final set; the five conditions
    4. the weights for 2027: additions to the line's weights, and the tier and gap columns (weights_ext2_2027.json)

Choices: the role columns that survive are the kept tiers; the gap is added if it passes beside them, and then each
kept tier must pass again beside the gap.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext2_read.py
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
FIT = {"0.10": "looks_cut10_held", "0.25": "looks_cut25_held", "0.50": "looks_cut50_held"}
UNSEEN = {"0.05": "early_cut05_held", "0.15": "early_cut15_held", "0.35": "early_cut35_held"}
THREE_Q = {"0.75": "early_cut75_held"}
FULL, HALF_LIFE, PENALTY = 0.75, 8.0, 1e-4
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
meta = json.loads((D / "names4.json").read_text())
AT = {n: i for i, n in enumerate(meta["names"])}
N = len(meta["names"])
TODAY, TIERS = meta["today"], meta["tiers"]
BASE = ["O:fitted", "D:fitted", *[f"O:{n}" for n in TODAY], *[f"D:{n}" for n in TODAY]]
NB = len(BASE)
LW = json.loads((D / "line_weights.json").read_text())
ROLE = {"O": "team_possession_share", "D": "garbage_time_share"}


def fade(share: float) -> float:
    return max(0.0, 1.0 - float(share) / FULL)


def inp(side, name):
    return ("input", side, name)


def tier(side, k):
    return ("tier", side, f"{ROLE[side]}@{TIERS[k]}")


def gapc(side):
    return ("gap", side, "gap")


PAIR = [inp("O", "twos_made_per100"), inp("O", "twos_missed_per100")]
OTHERS = [inp("O", "turnovers_per100"), inp("D", "teammates_offence_on")]


def column_name(c, shuffled=False) -> str:
    kind, side, name = c
    if kind == "input":
        return f"{side}:{'shuffledall_' if shuffled else ''}{name}"
    if kind == "tier":
        return f"{side}:{'shuffledtier' if shuffled else 'tier'}_{name}"
    return f"{side}:{'shuffledgap' if shuffled else 'gap'}"


def label(c) -> str:
    kind, side, name = c
    end = "offense" if side == "O" else "defense"
    return f"{end} {name.replace('@', ', tier ')}" if kind != "gap" else f"{end} missed-games gap"


CANDS = ([inp(s, n) for s in ("O", "D") for n in TODAY] + [tier(s, k) for s in ("O", "D") for k in range(5)]
         + [gapc(s) for s in ("O", "D")])
COLS = [("base", b) for b in BASE] + [(c, s) for c in CANDS for s in (False, True)]
POS = {key: i for i, key in enumerate(COLS)}
T_SELECT = np.zeros((N, len(COLS)))
T_SELECT[[AT[b] for b in BASE], np.arange(NB)] = 1.0
EARLY_ROWS = np.array([AT[column_name(c, s)] for c in CANDS for s in (False, True)])


def load(tag):
    out = {}
    for y in SEASONS:
        with np.load(D / f"sums4_{tag}" / f"season_{y}.npz") as data:
            out[y] = (rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"])),
                      float(data["season_share"]))
    return out


M = {}
for share, tag in {**FIT, **UNSEEN, **THREE_Q}.items():
    for y, (sums, s) in load(tag).items():
        t = T_SELECT.copy()
        t[EARLY_ROWS, np.arange(NB, len(COLS))] = fade(s)
        M[(share, y)] = rating_line.RatingSums(Q=t.T @ sums.Q @ t, c=t.T @ sums.c, yy=sums.yy, sw=sums.sw)
LINE_W = {y: np.array([LW[str(y)][b] for b in BASE]) for y in [*SEASONS, 2027]}
TRAIN = {}
for rated in [*SEASONS, 2027]:
    parts = [M[(share, y)].scaled(second_prior.season_weight(y, rated, HALF_LIFE)) for share in FIT for y in SEASONS
             if abs(y - rated) > 1]
    TRAIN[rated] = sum(parts[1:], parts[0])
print("sums combined", flush=True)
SOLVED: dict = {}


def solve(rated, cols):
    key = (rated, tuple(cols))
    if key not in SOLVED:
        train, at = TRAIN[rated], np.array([POS[k] for k in cols])
        gram = train.Q[np.ix_(at, at)]
        right = train.c[at] - train.Q[np.ix_(at, np.arange(NB))] @ LINE_W[rated]
        scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
        g = gram * np.outer(scale, scale)
        SOLVED[key] = np.linalg.solve(g + PENALTY * np.mean(np.diag(g)) * np.eye(len(at)), right * scale) * scale
    return SOLVED[key]


def error(sums, at, w):
    return float((sums.yy - 2.0 * w @ sums.c[at] + w @ sums.Q[np.ix_(at, at)] @ w) / sums.sw)


def changes(cols, shares, rated=SEASONS):
    out = {}
    for share in shares:
        row = []
        for y in rated:
            sums = M[(share, y)]
            before = error(sums, np.arange(NB), LINE_W[y])
            if not cols:
                row.append(0.0)
                continue
            at = np.concatenate([np.arange(NB), [POS[k] for k in cols]])
            row.append(error(sums, at, np.concatenate([LINE_W[y], solve(y, cols)])) - before)
        out[share] = np.array(row)
    return out


def summary(change, rated=SEASONS):
    change, seasons = np.asarray(change), np.asarray(rated)
    se = change.std(ddof=1) / np.sqrt(len(change))
    out = {"change": change.mean(), "se": se, "z": change.mean() / se if se > 0 else 0.0,
           "better": f"{int((change < 0).sum())} of {len(change)}"}
    for era, first, last in ERAS:
        out[era] = change[(seasons >= first) & (seasons <= last)].mean()
    return out


def R(cs):
    return [(c, False) for c in cs]


TWO = ("0.10", "0.25")


def marginal(with_cols, without_cols, rated=SEASONS, shares=TWO):
    a, b = changes(with_cols, shares, rated), changes(without_cols, shares, rated)
    return {s: a[s] - b[s] for s in shares}


def judged(rest, c, rated=SEASONS, what="", step=""):
    """The candidate c beside `rest` (real columns), beside its shuffled copy in its place: a row and the verdict."""
    real = marginal(R(rest) + [(c, False)], R(rest), rated)
    null = marginal(R(rest) + [(c, True)], R(rest), rated)
    ok = (all(summary(real[s], rated)[e] < 0 for s in TWO for e, _, _ in ERAS)
          and all(real[s].mean() < null[s].mean() for s in TWO))
    row = dict(step=step, beside=what, candidate=label(c), passes=ok)
    for s in TWO:
        sm = summary(real[s], rated)
        row.update({f"{s} change": sm["change"], f"{s} z": sm["z"], **{f"{s} {e}": sm[e] for e, _, _ in ERAS},
                    f"{s} shuffled": null[s].mean()})
    return row, ok


def procedure(rated=SEASONS, rows=None):
    """The registered pass on the seasons `rated`: the final set, and every row read on the way."""
    rows = [] if rows is None else rows
    role = {}
    for side in ("O", "D"):
        five = [tier(side, k) for k in range(5)]
        kept = []
        for c in five:
            row, ok = judged(PAIR + [x for x in five if x != c], c, rated, f"pair and the other four tiers",
                             "1. tiers")
            rows.append(row)
            if ok:
                kept.append(c)
        plain = inp(side, ROLE[side])
        rows.append(judged(PAIR, plain, rated, "pair", "1. plain role column, for reference")[0])
        g = gapc(side)
        rows.append(judged(PAIR, g, rated, "pair", "2. gap alone")[0])
        rows.append(judged(PAIR + [plain], g, rated, "pair and the plain role column", "2. gap beside role")[0])
        rows.append(judged(PAIR + [g], plain, rated, "pair and the gap", "2. role beside gap")[0])
        row, gap_ok = judged(PAIR + kept, g, rated, "pair and the kept tiers", "2. gap beside the kept tiers")
        rows.append(row)
        if gap_ok:
            still = []
            for c in kept:
                row, ok = judged(PAIR + [x for x in kept if x != c] + [g], c, rated, "pair, the other kept tiers, "
                                 "the gap", "2. kept tier beside the gap")
                rows.append(row)
                if ok:
                    still.append(c)
            kept = still + [g]
        role[side] = kept
    final = PAIR + role["O"] + role["D"]
    for c in OTHERS:
        rest = final + [x for x in OTHERS if x != c]
        row, ok = judged(rest, c, rated, "the pair, the role columns and the other of the two", "3. kept columns")
        rows.append(row)
        if ok:
            final.append(c)
    return final, rows


final, rows = procedure()
steps = pd.DataFrame(rows)
steps.to_csv(D / "ext2_steps.csv", index=False)
print("Every row read, change from adding the candidate, below 0 better")
show = ["step", "candidate", "passes", "0.10 change", "0.10 1997-2006", "0.10 2007-2016", "0.10 2017-2026",
        "0.10 shuffled", "0.25 change", "0.25 1997-2006", "0.25 2007-2016", "0.25 2017-2026", "0.25 shuffled"]
print(steps[show].round(3).to_string(index=False))
print("\nfinal set: " + ", ".join(label(c) for c in final))

# ---------------------------------------------------------------- the five conditions
ALL = (*FIT, *UNSEEN)
rows = []
pair_c = changes(R(PAIR), ALL)
final_c = changes(R(final), ALL)
null_c = changes([(c, True) for c in final], ALL)
for s in ALL:
    rows.append(dict(set="final set", share=s, **summary(final_c[s]), shuffled=null_c[s].mean()))
for s in ALL:
    rows.append(dict(set="final set less the pair", share=s, **summary(final_c[s] - pair_c[s])))
checks = pd.DataFrame(rows)
checks.to_csv(D / "ext2_checks.csv", index=False)
print("\nConditions 1 and 2: change against today's line, and against the pair")
print(checks.round(4).to_string(index=False))
worst = float(np.max(np.abs(changes(R(final), ("0.75",))["0.75"])))
print(f"\nthree quarters, 30 seasons: largest change {worst:.1e}")

extra_n = len(final) - len(PAIR)
null_rows, chosen = [], []
for step in range(1, extra_n + 3):
    base = changes(R(PAIR) + [(c, True) for c in chosen], TWO)
    best = None
    for c in CANDS:
        if c in chosen or c in PAIR:
            continue
        r = changes(R(PAIR) + [(x, True) for x in chosen + [c]], TWO)
        gain = (r["0.10"] - base["0.10"]).mean() + (r["0.25"] - base["0.25"]).mean()
        if best is None or gain < best[0]:
            best = (gain, c)
    chosen.append(best[1])
    total = changes(R(PAIR) + [(x, True) for x in chosen], TWO)
    null_rows.append(dict(step=step, picked=f"shuffled {label(best[1])}",
                          beyond_pair_tenth=(total["0.10"] - pair_c["0.10"]).mean(),
                          beyond_pair_quarter=(total["0.25"] - pair_c["0.25"]).mean()))
null = pd.DataFrame(null_rows)
null.to_csv(D / "ext2_null.csv", index=False)
print("\nShuffled copies alone, from the pair, best pick at each step")
print(null.round(4).to_string(index=False))
print(f"the final set beyond the pair: tenth {(final_c['0.10'] - pair_c['0.10']).mean():+.4f}, quarter "
      f"{(final_c['0.25'] - pair_c['0.25']).mean():+.4f}")

ODD, EVEN = [y for y in SEASONS if y % 2], [y for y in SEASONS if not y % 2]
split = []
for pick_name, pick, score in (("even", EVEN, ODD), ("odd", ODD, EVEN)):
    chosen, _ = procedure(pick)
    r, p = changes(R(chosen), TWO, score), changes(R(PAIR), TWO, score)
    for s in TWO:
        split.append(dict(chosen_on=pick_name, columns=", ".join(label(c) for c in chosen if c not in PAIR),
                          share=s, **{f"vs pair {k}": v for k, v in summary(r[s] - p[s], score).items()}))
split = pd.DataFrame(split)
split.to_csv(D / "ext2_split.csv", index=False)
print("\nChosen on one half of the seasons, scored on the other, against the pair")
print(split.round(4).to_string(index=False))

# ---------------------------------------------------------------- the weights, and what each counts early
rows = []
w27 = solve(2027, R(final))
for k, c in enumerate(final):
    by = np.array([solve(y, R(final))[k] for y in SEASONS])
    line_name = f"{c[1]}:{c[2].split('@')[0]}" if c[0] != "gap" else None
    row = dict(column=label(c), early_weight_2027=w27[k], early_range=f"{by.min():+.3f} to {by.max():+.3f}",
               seasons_below_0=int((by < 0).sum()))
    if line_name:
        line = LW["2027"][line_name]
        row["line_weight_2027"] = line
        for s in (0.10, 0.25):
            row[f"counts at {s:.2f}"] = (line + fade(s) * w27[k]) / line
    rows.append(row)
weights = pd.DataFrame(rows)
weights.to_csv(D / "ext2_weights.csv", index=False)
print("\nThe final set's weights; 'counts at' is the input's whole weight at that share over today's, for that tier")
print(weights.round(3).to_string(index=False))
additions = {"O": {}, "D": {}}
extras = []
for c, w in zip(final, w27):
    kind, side, name = c
    if kind == "input":
        additions[side][name] = float(w)
    else:
        extras.append(dict(kind=kind, side=side, input=name.split("@")[0] if kind == "tier" else "gap",
                           tier=TIERS.index(name.split("@")[1]) if kind == "tier" else None, weight=float(w)))
(D / "weights_ext2_2027.json").write_text(json.dumps(dict(
    columns=[list(c) for c in final], early_weights=list(map(float, w27)), additions=additions, extras=extras,
    fade_through=FULL, trained_on="1997-2025, the seasons more than one from 2027"), indent=1))
print("wrote weights_ext2_2027.json")
