"""Read-only: the lead's attacks on the early-season result (2026-11-30, after early_read.py), from saved sums.

The method is early_read.py's: today's line held as fitted on the random three-quarter tests; each early column the
input as the line reads it times g(s) = 1 - s / 0.75, below three quarters, its one weight fitted on the other seasons'
season-so-far tests at a tenth, a quarter and a half together, seasons more than one away, faded at half-life 8, the
line's penalty.  Sums: outputs/direct/early/sums2_<tag> (early_sums.py --second), which add the role and body inputs
shuffled and a second shuffle of every own-box input.

    A. fouls beside height, weight, share of games started and share of team possessions, each as an early column
    B. the forward steps on shuffled candidates only, two shuffles: what the steps find from nothing
    C. the inputs chosen on odd seasons and scored on even ones, then the reverse
    D. the two-point pair alone: checks 1 and 2, and its weights for 2027 (weights_pair_2027.json)
    E. a twentieth of a season: today's line, the final set with the fade as registered, and with the fade held at its
       value at a tenth for any smaller share

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/follow_read.py
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
pd.set_option("display.max_columns", 40)
SEASONS = list(range(1997, 2027))
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))
FIT = {"0.10": "looks_cut10_held", "0.25": "looks_cut25_held", "0.50": "looks_cut50_held"}
OTHER = {"0.15": "early_cut15_held", "0.35": "early_cut35_held", "0.05": "early_cut05_held"}
FULL, HALF_LIFE, PENALTY = 0.75, 8.0, 1e-4
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
LOOKS = OUT / "direct" / "looks"
FINAL = ["O:twos_made_per100", "O:fouls_per100", "O:twos_missed_per100", "O:turnovers_per100"]
PAIR = ["O:twos_made_per100", "O:twos_missed_per100"]


def fade(share: float) -> float:
    return max(0.0, 1.0 - float(share) / FULL)


def fade_held(share: float) -> float:
    """The fade held at its value at a tenth for any smaller share."""
    return fade(max(float(share), 0.10))


meta = json.loads((D / "names2.json").read_text())
AT = {n: i for i, n in enumerate(meta["names"])}
OWN_BOX, ROLE = meta["own_box"], meta["role"]
BASE = ["O:fitted", "D:fitted", *[f"O:{n}" for n in meta["today"]], *[f"D:{n}" for n in meta["today"]]]
BASE_AT = np.array([AT[n] for n in BASE])
NB = len(BASE)


def load(directory, with_share=True) -> dict:
    out = {}
    for season in SEASONS:
        with np.load(directory / f"season_{season}.npz") as data:
            sums = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]), sw=float(data["sw"]))
            out[season] = (sums, float(data["season_share"]) if with_share else 1.0)
    return out


looks_meta = json.loads((LOOKS / "names.json").read_text())
looks_at = np.array([{n: i for i, n in enumerate(looks_meta["names"])}[n] for n in BASE])
random = {y: s for y, (s, _) in load(LOOKS / "sums", with_share=False).items()}


def line_weights(rated: int) -> np.ndarray:
    parts = [random[y].scaled(second_prior.season_weight(y, rated, HALF_LIFE)) for y in SEASONS if abs(y - rated) > 1]
    return rating_line._solve(sum(parts[1:], parts[0]), looks_at, PENALTY)


LINE_W = {y: line_weights(y) for y in SEASONS}
date = {share: load(D / f"sums2_{tag}") for share, tag in {**FIT, **OTHER}.items()}


def augmented(sums, g: float, early: list):
    transform = np.zeros((sums.Q.shape[0], NB + len(early)))
    transform[BASE_AT, np.arange(NB)] = 1.0
    for k, name in enumerate(early):
        transform[AT[name], NB + k] = g
    return rating_line.RatingSums(Q=transform.T @ sums.Q @ transform, c=transform.T @ sums.c, yy=sums.yy, sw=sums.sw)


def error(sums, w) -> float:
    return float((sums.yy - 2.0 * w @ sums.c + w @ sums.Q @ w) / sums.sw)


def solve_early(train, w_line):
    gram = train.Q[NB:, NB:]
    right = train.c[NB:] - train.Q[NB:, :NB] @ w_line
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
    g = gram * np.outer(scale, scale)
    return np.linalg.solve(g + PENALTY * np.mean(np.diag(g)) * np.eye(len(right)), right * scale) * scale


TRAIN_CACHE: dict = {}


def fit_weights(early: list, rated: int) -> np.ndarray:
    key = (tuple(early), rated)
    if key not in TRAIN_CACHE:
        parts = [augmented(date[share][y][0], fade(date[share][y][1]), early)
                 .scaled(second_prior.season_weight(y, rated, HALF_LIFE))
                 for share in FIT for y in SEASONS if abs(y - rated) > 1]
        TRAIN_CACHE[key] = solve_early(sum(parts[1:], parts[0]), LINE_W[rated])
    return TRAIN_CACHE[key]


def changes(early: list, shares, rated=SEASONS, fader=fade) -> dict:
    """{share: per-season change against today's line, for the seasons `rated`}."""
    out = {}
    for share in shares:
        row = []
        for y in rated:
            sums, s = date[share][y]
            before = error(augmented(sums, fader(s), []), LINE_W[y])
            if not early:
                row.append(0.0)
                continue
            w = np.concatenate([LINE_W[y], fit_weights(early, y)])
            row.append(error(augmented(sums, fader(s), early), w) - before)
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


def gain_rows(label, real, null=None, shares=("0.10", "0.25"), rated=SEASONS) -> list:
    rows = []
    for share in shares:
        r = summary(real[share], rated)
        row = dict(what=label, share=share, **r)
        if null is not None:
            row["shuffled"] = null[share].mean()
        rows.append(row)
    return rows


def passes(real, null, rated=SEASONS, need_null=True) -> bool:
    ok = all(summary(real[s], rated)[e] < 0 for s in ("0.10", "0.25") for e, _, _ in ERAS)
    if need_null:
        ok = ok and all(real[s].mean() < null[s].mean() for s in ("0.10", "0.25"))
    return ok


def minus(a, b):
    return {s: a[s] - b[s] for s in a}


def show(title, rows):
    print(f"\n{title}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    return rows


every = []
# ---------------------------------------------------------------- A. fouls against height, weight, starts, possessions
B0 = ["O:twos_made_per100", "O:twos_missed_per100", "O:turnovers_per100"]
R = [f"O:{n}" for n in ROLE]
base0 = changes(B0, FIT)
baseR = changes(B0 + R, FIT)
rows = []
rows += gain_rows("fouls beside the other three", minus(changes(B0 + ["O:fouls_per100"], FIT), base0),
                  minus(changes(B0 + ["O:shuffled_fouls_per100"], FIT), base0), FIT)
rows += gain_rows("fouls beside the other three and all four role and body", minus(
    changes(B0 + R + ["O:fouls_per100"], FIT), baseR), minus(changes(B0 + R + ["O:shuffled_fouls_per100"], FIT), baseR),
    FIT)
rows += gain_rows("the four role and body together, in fouls' place", minus(baseR, base0), None, FIT)
for x in R:
    rows += gain_rows(f"fouls beside the other three and {x[2:]}", minus(
        changes(B0 + [x, "O:fouls_per100"], FIT), changes(B0 + [x], FIT)), None, FIT)
for x in R:
    real = minus(changes(B0 + [x], FIT), base0)
    null = minus(changes(B0 + [x.replace("O:", "O:shuffled_")], FIT), base0)
    rows += gain_rows(f"{x[2:]} in fouls' place", real, null, FIT)
    rows[-1]["passes"] = rows[-2]["passes"] = rows[-3]["passes"] = passes(real, null)
every += show("A. Fouls against the role and body inputs, each an early column; change against the set named", rows)
pd.DataFrame(rows).to_csv(D / "follow_fouls.csv", index=False)

# ---------------------------------------------------------------- B. the forward steps on shuffled candidates only
rows = []
for draw in ("shuffled_", "shuffled2_"):
    pool = [f"{side}:{draw}{n}" for side in ("O", "D") for n in OWN_BOX]
    chosen, so_far = [], {s: np.zeros(len(SEASONS)) for s in FIT}
    for step in range(1, 5):
        best = None
        for name in pool:
            if name in chosen:
                continue
            real = minus(changes(chosen + [name], ("0.10", "0.25")), {s: so_far[s] for s in ("0.10", "0.25")})
            gain = real["0.10"].mean() + real["0.25"].mean()
            if best is None or gain < best[0]:
                best = (gain, name, real)
        gain, name, real = best
        chosen.append(name)
        so_far = changes(chosen, FIT)
        total = {s: summary(so_far[s]) for s in FIT}
        rows.append(dict(draw=draw.rstrip("_"), step=step, picked=name, step_tenth=real["0.10"].mean(),
                         step_quarter=real["0.25"].mean(), would_pass_eras=passes(real, None, need_null=False),
                         set_tenth=total["0.10"]["change"], set_tenth_z=total["0.10"]["z"],
                         set_quarter=total["0.25"]["change"], set_quarter_z=total["0.25"]["z"],
                         set_half=total["0.50"]["change"]))
        print(rows[-1], flush=True)
show("B. Forward steps on shuffled candidates only, the best pick at each step whether it passes or not", rows)
pd.DataFrame(rows).to_csv(D / "follow_null_steps.csv", index=False)

# ---------------------------------------------------------------- C. chosen on one half of the seasons, scored on the other
ODD, EVEN = [y for y in SEASONS if y % 2], [y for y in SEASONS if not y % 2]
cands = [f"{side}:{n}" for side in ("O", "D") for n in OWN_BOX]
rows, scored = [], []
for name_pick, pick, score in (("odd", ODD, EVEN), ("even", EVEN, ODD)):
    chosen = []
    first = "O:twos_made_per100"
    real = changes([first], ("0.10", "0.25"), pick)
    null = changes(["O:shuffled_twos_made_per100"], ("0.10", "0.25"), pick)
    if passes(real, null, pick):
        chosen.append(first)
        while True:
            so_far = changes(chosen, ("0.10", "0.25"), pick)
            best = None
            for name in cands:
                if name in chosen:
                    continue
                real = minus(changes(chosen + [name], ("0.10", "0.25"), pick), so_far)
                null = minus(changes(chosen + [name.replace(":", ":shuffled_")], ("0.10", "0.25"), pick), so_far)
                if passes(real, null, pick):
                    gain = real["0.10"].mean() + real["0.25"].mean()
                    if best is None or gain < best[0]:
                        best = (gain, name)
            if best is None:
                break
            chosen.append(best[1])
    print(f"chosen on {name_pick} seasons: {chosen}", flush=True)
    for label, early in ((f"chosen on {name_pick}: {', '.join(c[2:] for c in chosen)}", chosen),
                         ("the four chosen on all 30", FINAL)):
        got = changes(early, ("0.10", "0.25", "0.50"), score)
        for share in got:
            row = dict(chosen_on=name_pick, scored_on="even" if name_pick == "odd" else "odd", set=label, share=share,
                       **summary(got[share], score))
            scored.append(row)
show("C. Inputs chosen on one half of the seasons, scored on the other half", scored)
pd.DataFrame(scored).to_csv(D / "follow_split.csv", index=False)

# ---------------------------------------------------------------- D. the two-point pair alone
rows = []
shares = ("0.10", "0.25", "0.50", "0.15", "0.35")
for label, early in (("two-point pair", PAIR), ("four inputs", FINAL)):
    real = changes(early, shares)
    null = changes([n.replace(":", ":shuffled_") for n in early], shares)
    rows += gain_rows(label, real, null, shares)
show("D. Checks 1 and 2 for the two-point pair, beside the four inputs", rows)
pd.DataFrame(rows).to_csv(D / "follow_pair.csv", index=False)


def weights_2027(early):
    parts = [augmented(date[share][y][0], fade(date[share][y][1]), early)
             .scaled(second_prior.season_weight(y, 2027, HALF_LIFE))
             for share in FIT for y in SEASONS if abs(y - 2027) > 1]
    every_season = [random[y].scaled(second_prior.season_weight(y, 2027, HALF_LIFE)) for y in SEASONS]
    w_line = rating_line._solve(sum(every_season[1:], every_season[0]), looks_at, PENALTY)
    return w_line, solve_early(sum(parts[1:], parts[0]), w_line)


w_line, w_pair = weights_2027(PAIR)
(D / "weights_pair_2027.json").write_text(json.dumps(dict(
    inputs=[n.split(":") for n in PAIR], early_weights=list(map(float, w_pair)), fade_through=FULL,
    trained_on="1997-2025, the seasons more than one from 2027"), indent=1))
print("the pair's 2027 weights: " + ", ".join(f"{n} line {w_line[BASE.index(n)]:+.3f} early {w:+.3f}"
                                              for n, w in zip(PAIR, w_pair)))

# ---------------------------------------------------------------- E. a twentieth of a season
rows = []
shares05 = [s for _, s in date["0.05"].values()]
print(f"\nthe twentieth's shares: {min(shares05):.4f} to {max(shares05):.4f}")
for label, early, fader in (("four inputs, fade as registered", FINAL, fade),
                            ("four inputs, fade held at a tenth's", FINAL, fade_held),
                            ("two-point pair, fade as registered", PAIR, fade),
                            ("two-point pair, fade held at a tenth's", PAIR, fade_held)):
    rows += gain_rows(label, changes(early, ("0.05",), fader=fader), None, ("0.05",))
held = changes(FINAL, ("0.05",), fader=fade_held)["0.05"]
free = changes(FINAL, ("0.05",), fader=fade)["0.05"]
rows.append(dict(what="four inputs: registered fade less held fade", share="0.05", **summary(free - held)))
show("E. A twentieth of a season, against today's line", rows)
pd.DataFrame(rows).to_csv(D / "follow_twentieth.csv", index=False)
