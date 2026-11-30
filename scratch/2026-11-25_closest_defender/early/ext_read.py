"""Read-only: the rest of Box Adj's line offered an early column (notes/DECISIONS.md, "The rest of Box Adj's line offered
an early column: the extension and its rule", registered 2026-11-30 before any result).

The method is early_read.py's: today's line held as fitted on the random three-quarter tests; an early column is a
column of the line times g(s) = 1 - s / 0.75 below three quarters; its one weight fitted on the other seasons' tests at
a tenth, a quarter and a half together, seasons more than one away, faded at half-life 8, the line's penalty.

Candidates, on each end:
    group  the part of the line a group of inputs makes: each input's column times the weight that season's own line
           gives it (line_weights.json), so a weight of -1 leaves the group out at a season's first game.  Combined
           from the per-input sums, which is exactly what adding g x w x (the line's weight) to each input's weight does
           in the build, the box-score prior's own handling of team totals included.  Checked against the group built
           as one column (early_sums.py --third) on the groups without the box-score prior.
    input  one input of the line.
Each beside its shuffled copy (sums3: every input and every group shuffled among the season's players).

Steps, as registered: from the two-point pair, forward, groups first until none passes, then single inputs beside
whatever is in; the passing candidate with the largest gain at a tenth plus a quarter is added; at most eight columns in
all.  The pass rule: better at a tenth and at a quarter in each era, and better than its shuffled copy over the 30
seasons at both shares.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext_read.py
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_columns", 40)
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
FIT = {"0.10": "looks_cut10_held", "0.25": "looks_cut25_held", "0.50": "looks_cut50_held"}
UNSEEN = {"0.05": "early_cut05_held", "0.15": "early_cut15_held", "0.35": "early_cut35_held"}
FULL, HALF_LIFE, PENALTY, CAP = 0.75, 8.0, 1e-4, 8
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
meta = json.loads((D / "names3.json").read_text())
AT = {n: i for i, n in enumerate(meta["names"])}
N = len(meta["names"])
TODAY, GROUPS = meta["today"], meta["groups"]
BASE = ["O:fitted", "D:fitted", *[f"O:{n}" for n in TODAY], *[f"D:{n}" for n in TODAY]]
NB = len(BASE)
LW = json.loads((D / "line_weights.json").read_text())
PAIR = [("input", "O", "twos_made_per100"), ("input", "O", "twos_missed_per100")]


def fade(share: float) -> float:
    return max(0.0, 1.0 - float(share) / FULL)


def label(c) -> str:
    kind, side, name = c
    end = "offense" if side == "O" else "defense"
    return f"{end} {'group ' if kind == 'group' else ''}{name}"


def loading(c, season: int, shuffled: bool = False, explicit: bool = False) -> np.ndarray:
    """The candidate's column as a combination of the sums' columns, for a test of `season`."""
    kind, side, name = c
    v = np.zeros(N)
    if kind == "input":
        v[AT[f"{side}:{'shuffledall_' if shuffled else ''}{name}"]] = 1.0
    elif shuffled:
        v[AT[f"{side}:shuffledgroup_{name}"]] = 1.0
    elif explicit:
        v[AT[f"{side}:group_{name}"]] = 1.0
    else:
        for n in GROUPS[name]:
            v[AT[f"{side}:{n}"]] = LW[str(season)][f"{side}:{n}"]
    return v


# ---------------------------------------------------------------- the candidates and their spread
CANDS = [("group", side, g) for side in ("O", "D") for g in GROUPS] + [("input", side, n) for side in ("O", "D")
                                                                      for n in TODAY]


def load(tag: str) -> dict:
    out = {}
    for y in SEASONS:
        with np.load(D / f"sums3_{tag}" / f"season_{y}.npz") as data:
            out[y] = (rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"])),
                      float(data["season_share"]))
    return out


raw = {share: load(tag) for share, tag in {**FIT, **UNSEEN}.items()}
probe = raw["0.25"][2016][0]
CANDS = [c for c in CANDS if loading(c, 2016) @ probe.Q @ loading(c, 2016) / probe.sw > 1e-10
         and c not in PAIR] + PAIR
print(f"{len(CANDS)} candidates with spread, both ends, the pair included")

# every column: base, then each candidate real and shuffled
COLS = [("base", b) for b in BASE] + [(c, s) for c in CANDS for s in (False, True)]
POS = {key: i for i, key in enumerate(COLS)}


def transform(season: int, g: float) -> np.ndarray:
    t = np.zeros((N, len(COLS)))
    t[[AT[b] for b in BASE], np.arange(NB)] = 1.0
    for c in CANDS:
        for s in (False, True):
            t[:, POS[(c, s)]] = g * loading(c, season, shuffled=s)
    return t


M = {}
for share, seasons in raw.items():
    for y, (sums, s) in seasons.items():
        t = transform(y, fade(s))
        M[(share, y)] = rating_line.RatingSums(Q=t.T @ sums.Q @ t, c=t.T @ sums.c, yy=sums.yy, sw=sums.sw)
print("sums combined", flush=True)

# today's line held, from the random three-quarter tests (line_weights.json holds it per season)
LINE_W = {y: np.array([LW[str(y)][b] for b in BASE]) for y in SEASONS}
TRAIN = {}
for rated in [*SEASONS, 2027]:
    parts = [M[(share, y)].scaled(second_prior.season_weight(y, rated, HALF_LIFE)) for share in FIT for y in SEASONS
             if abs(y - rated) > 1]
    TRAIN[rated] = sum(parts[1:], parts[0])
LINE_W[2027] = np.array([LW["2027"][b] for b in BASE])


def positions(cols) -> np.ndarray:
    return np.array([POS[k] for k in cols], dtype=int)


SOLVED: dict = {}


def solve(rated: int, cols) -> np.ndarray:
    key = (rated, tuple(cols))
    if key not in SOLVED:
        SOLVED[key] = _solve(rated, cols)
    return SOLVED[key]


def _solve(rated: int, cols) -> np.ndarray:
    train, at = TRAIN[rated], positions(cols)
    gram = train.Q[np.ix_(at, at)]
    right = train.c[at] - train.Q[np.ix_(at, np.arange(NB))] @ LINE_W[rated]
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
    g = gram * np.outer(scale, scale)
    return np.linalg.solve(g + PENALTY * np.mean(np.diag(g)) * np.eye(len(at)), right * scale) * scale


def error(sums, at, w) -> float:
    return float((sums.yy - 2.0 * w @ sums.c[at] + w @ sums.Q[np.ix_(at, at)] @ w) / sums.sw)


def changes(cols, shares, rated=SEASONS) -> dict:
    out = {}
    base_at = np.arange(NB)
    for share in shares:
        row = []
        for y in rated:
            sums = M[(share, y)]
            before = error(sums, base_at, LINE_W[y])
            if not cols:
                row.append(0.0)
                continue
            w = np.concatenate([LINE_W[y], solve(y, cols)])
            row.append(error(sums, np.concatenate([base_at, positions(cols)]), w) - before)
        out[share] = np.array(row)
    return out


def summary(change, rated=SEASONS) -> dict:
    change, seasons = np.asarray(change), np.asarray(rated)
    se = change.std(ddof=1) / np.sqrt(len(change))
    out = {"change": change.mean(), "se": se, "z": change.mean() / se if se > 0 else 0.0,
           "better": f"{int((change < 0).sum())} of {len(change)}"}
    for era, first, last in ERAS:
        out[era] = change[(seasons >= first) & (seasons <= last)].mean()
    return out


def real(cs):
    return [(c, False) for c in cs]


def shuf(cs):
    return [(c, True) for c in cs]


TWO = ("0.10", "0.25")


def step_rows(chosen, pool, rated, step, phase):
    """Every candidate of `pool` beside `chosen`: its rows and whether it passes."""
    before = changes(real(chosen), TWO, rated)
    rows, verdicts = [], []
    for c in pool:
        r = changes(real(chosen) + real([c]), TWO, rated)
        n = changes(real(chosen) + shuf([c]), TWO, rated)
        r = {s: r[s] - before[s] for s in TWO}
        n = {s: n[s] - before[s] for s in TWO}
        ok = (all(summary(r[s], rated)[e] < 0 for s in TWO for e, _, _ in ERAS)
              and all(r[s].mean() < n[s].mean() for s in TWO))
        row = dict(phase=phase, step=step, candidate=label(c), passes=ok)
        for s in TWO:
            sm = summary(r[s], rated)
            row.update({f"{s} change": sm["change"], f"{s} z": sm["z"], f"{s} better": sm["better"],
                        **{f"{s} {e}": sm[e] for e, _, _ in ERAS}, f"{s} shuffled": n[s].mean()})
        rows.append(row)
        verdicts.append((ok, r["0.10"].mean() + r["0.25"].mean(), c))
    return rows, verdicts


def forward(rated, start, tag):
    chosen, rows, step = list(start), [], 0
    for phase, kind in (("groups", "group"), ("single inputs", "input")):
        while len(chosen) < CAP:
            step += 1
            pool = [c for c in CANDS if c[0] == kind and c not in chosen]
            got, verdicts = step_rows(chosen, pool, rated, step, phase)
            rows += got
            passing = sorted((gain, c) for ok, gain, c in verdicts if ok)
            print(f"{tag} step {step} ({phase}): {sum(ok for ok, _, _ in verdicts)} of {len(pool)} pass"
                  + (f"; added {label(passing[0][1])}" if passing else ""), flush=True)
            if not passing:
                break
            chosen.append(passing[0][1])
    return chosen, rows


# ---------------------------------------------------------------- the group sums both ways
gap = 0.0
for share in ("0.25",):
    for y in SEASONS:
        sums = raw[share][y][0]
        for side in ("O", "D"):
            for g in ("role", "on_court", "bench", "team_on", "team_off", "own_box", "body", "other_box"):
                c = ("group", side, g)
                a, b = loading(c, y), loading(c, y, explicit=True)
                base_rows = sums.Q[[AT[name] for name in BASE]]
                pairs = ((a @ sums.Q @ a, b @ sums.Q @ b), (a @ sums.c, b @ sums.c))
                gap = max(gap, *(abs(x - z) / max(abs(z), 1e-12) for x, z in pairs),
                          float(np.max(np.abs(base_rows @ a - base_rows @ b)) / max(np.max(np.abs(base_rows @ b)),
                                                                                      1e-12)))
print(f"groups combined from the per-input sums against the same groups built as one column, the quarter's tests, "
      f"seven groups on each end, 30 seasons: largest relative gap {gap:.1e}")

# ---------------------------------------------------------------- the steps
final, rows = forward(SEASONS, PAIR, "all 30")
steps = pd.DataFrame(rows)
steps.to_csv(D / "ext_steps.csv", index=False)
print("\nfinal set: " + ", ".join(label(c) for c in final))

# ---------------------------------------------------------------- the checks
ALL = (*FIT, *UNSEEN)


def check_table(cols_list):
    out = []
    for name, cs in cols_list:
        r = changes(real(cs), ALL)
        n = changes(shuf(cs), ALL)
        for s in ALL:
            out.append(dict(set=name, share=s, **summary(r[s]), shuffled=n[s].mean()))
    return out


checks = pd.DataFrame(check_table([("two-point pair", PAIR), ("final set", final)]))
extra = []
rp, rf = changes(real(PAIR), ALL), changes(real(final), ALL)
for s in ALL:
    extra.append(dict(set="final set less the pair", share=s, **summary(rf[s] - rp[s])))
checks = pd.concat([checks, pd.DataFrame(extra)], ignore_index=True)
checks.to_csv(D / "ext_checks.csv", index=False)
print("\nChecks: change against today's line, and the final set against the pair; below 0 better")
print(checks.round(4).to_string(index=False))

# three quarters: the same early columns from the per-input sums at 0.75, the fade 0 there
names1 = json.loads((D / "names.json").read_text())["names"]
at1 = {n: i for i, n in enumerate(names1)}
worst = 0.0
for y in SEASONS:
    with np.load(D / "sums_early_cut75_held" / f"season_{y}.npz") as data:
        Q, c, yy, sw, s = data["Q"], data["c"], float(data["yy"]), float(data["sw"]), float(data["season_share"])
    t = np.zeros((len(names1), NB + len(final)))
    t[[at1[b] for b in BASE], np.arange(NB)] = 1.0
    for k, cand in enumerate(final):
        v = loading(cand, y)
        for i in np.flatnonzero(v):
            t[at1[meta["names"][i]], NB + k] = fade(s) * v[i]
    sums = rating_line.RatingSums(Q=t.T @ Q @ t, c=t.T @ c, yy=yy, sw=sw)
    w = np.concatenate([LINE_W[y], solve(y, real(final))])
    worst = max(worst, abs(error(sums, np.arange(len(w)), w) - error(sums, np.arange(NB), LINE_W[y])))
print(f"\nthree quarters, 30 seasons: largest change {worst:.1e}")

# ---------------------------------------------------------------- the shuffled-only steps and the split
n_extra = len(final) - len(PAIR)
rows = []
chosen = list(PAIR)
pool = [c for c in CANDS if c not in PAIR]
for step in range(1, max(n_extra, 1) + 3):
    before = changes(real(PAIR) + shuf([c for c in chosen if c not in PAIR]), TWO)
    best = None
    for c in pool:
        if c in chosen:
            continue
        r = changes(real(PAIR) + shuf([x for x in chosen if x not in PAIR] + [c]), TWO)
        r = {s: r[s] - before[s] for s in TWO}
        gain = r["0.10"].mean() + r["0.25"].mean()
        if best is None or gain < best[0]:
            best = (gain, c, r)
    gain, c, r = best
    chosen.append(c)
    total = changes(real(PAIR) + shuf([x for x in chosen if x not in PAIR]), TWO)
    rows.append(dict(step=step, picked=f"shuffled {label(c)}", step_tenth=r["0.10"].mean(),
                     step_quarter=r["0.25"].mean(),
                     every_era=all(summary(r[s])[e] < 0 for s in TWO for e, _, _ in ERAS),
                     beyond_pair_tenth=(total["0.10"] - rp["0.10"]).mean(),
                     beyond_pair_quarter=(total["0.25"] - rp["0.25"]).mean()))
    print(rows[-1], flush=True)
null = pd.DataFrame(rows)
null.to_csv(D / "ext_null_steps.csv", index=False)
print("\nShuffled copies alone, from the pair: the best pick at each step, passing or not")
print(null.round(4).to_string(index=False))
print(f"the final set beyond the pair: tenth {(rf['0.10'] - rp['0.10']).mean():+.4f}, quarter "
      f"{(rf['0.25'] - rp['0.25']).mean():+.4f}")

ODD, EVEN = [y for y in SEASONS if y % 2], [y for y in SEASONS if not y % 2]
split = []
for pick_name, pick, score in (("even", EVEN, ODD), ("odd", ODD, EVEN)):
    chosen, got = forward(pick, PAIR, f"chosen on {pick_name}")
    pd.DataFrame(got).to_csv(D / f"ext_steps_{pick_name}.csv", index=False)
    for name, cs in ((f"chosen on {pick_name}", chosen), ("final set", final)):
        r = changes(real(cs), ("0.10", "0.25", "0.50"), score)
        p = changes(real(PAIR), ("0.10", "0.25", "0.50"), score)
        for s in r:
            split.append(dict(chosen_on=pick_name, scored_on="odd" if pick_name == "even" else "even", set=name,
                              columns=", ".join(label(c) for c in cs if c not in PAIR), share=s,
                              **{f"vs line {k}": v for k, v in summary(r[s], score).items() if k in ("change", "z")},
                              **{f"vs pair {k}": v for k, v in summary(r[s] - p[s], score).items()}))
split = pd.DataFrame(split)
split.to_csv(D / "ext_split.csv", index=False)
print("\nChosen on one half of the seasons, scored on the other")
print(split.round(4).to_string(index=False))

# ---------------------------------------------------------------- the weights and the stand-in test
rows = []
for k, cand in enumerate(final):
    by = np.array([solve(y, real(final))[k] for y in SEASONS])
    w27 = solve(2027, real(final))[k]
    row = dict(column=label(cand), early_weight_2027=w27, early_range=f"{by.min():+.3f} to {by.max():+.3f}",
               seasons_below_0=int((by < 0).sum()))
    if cand[0] == "input":
        line = LW["2027"][f"{cand[1]}:{cand[2]}"]
        row["line_weight_2027"] = line
        for s in (0.10, 0.25):
            row[f"counts at {s:.2f}"] = (line + fade(s) * w27) / line
    else:
        for s in (0.10, 0.25):
            row[f"counts at {s:.2f}"] = 1.0 + fade(s) * w27
    rows.append(row)
weights = pd.DataFrame(rows)
weights.to_csv(D / "ext_weights.csv", index=False)
print("\nThe kept columns' weights; 'counts at' is the input or group's whole weight at that share over today's")
print(weights.round(3).to_string(index=False))

rows = []
for cand in final:
    if cand in PAIR:
        continue
    rest = [c for c in final if c != cand]
    base = changes(real(rest), TWO)
    best = None
    for c in CANDS:
        if c in final:
            continue
        r = changes(real(rest + [c]), TWO)
        gain = (r["0.10"] - base["0.10"]).mean() + (r["0.25"] - base["0.25"]).mean()
        if best is None or gain < best[0]:
            best = (gain, c)
    rival = best[1]
    own = changes(real(final), TWO)
    beside = changes(real(rest + [rival]), TWO)
    both = changes(real(rest + [rival, cand]), TWO)
    rows.append(dict(kept=label(cand), best_rival=label(rival),
                     kept_gain_tenth=(own["0.10"] - base["0.10"]).mean(),
                     kept_gain_quarter=(own["0.25"] - base["0.25"]).mean(),
                     rival_gain_tenth=(beside["0.10"] - base["0.10"]).mean(),
                     rival_gain_quarter=(beside["0.25"] - base["0.25"]).mean(),
                     kept_beside_rival_tenth=(both["0.10"] - beside["0.10"]).mean(),
                     kept_beside_rival_quarter=(both["0.25"] - beside["0.25"]).mean(),
                     kept_beside_rival_eras=", ".join(f"{summary(both[s] - beside[s])[e]:+.3f}" for s in TWO
                                                       for e, _, _ in ERAS)))
standin = pd.DataFrame(rows)
standin.to_csv(D / "ext_standin.csv", index=False)
print("\nStand-in test: each kept column beside the best other candidate in its place")
print(standin.round(4).to_string(index=False))

# ---------------------------------------------------------------- the weights for 2027, as additions to the line's
w27 = solve(2027, real(final))
additions = {"O": {}, "D": {}}
for cand, w in zip(final, w27):
    kind, side, name = cand
    members = [name] if kind == "input" else GROUPS[name]
    for n in members:
        amount = w if kind == "input" else w * LW["2027"][f"{side}:{n}"]
        additions[side][n] = additions[side].get(n, 0.0) + float(amount)
(D / "weights_ext_2027.json").write_text(json.dumps(dict(
    columns=[list(c) for c in final], early_weights=list(map(float, w27)), additions=additions, fade_through=FULL,
    trained_on="1997-2025, the seasons more than one from 2027"), indent=1))
print("\nwrote weights_ext_2027.json")
