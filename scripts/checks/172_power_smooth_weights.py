"""Check 172: the Power page's multipliers as one smooth curve per side, against check 166's line through six days.

Multiplier at share s of the regular season = level + extra x exp(-s / pace): a level and an extra for each side, one
pace for both.  Example, level 1.00, extra 1.20, pace 0.15: 1.62 at 10% of the season, 1.04 at 50%, 1.01 at 75%.
notes/DECISIONS.md, "Check 172", holds the method and the rule, written before any result.  After a new build
of the ratings: rebuild the ten folders of season-so-far ratings, delete outputs/check172_days.pkl, run this, read the table, then run it with --write.

    python scripts/checks/172_power_smooth_weights.py [--write]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def load_166():
    """Check 166 as a module; checks 165, 163, 160 and 159 come with it."""
    spec = importlib.util.spec_from_file_location(
        "check166", ROOT / "scripts" / "checks" / "166_power_forecast_refit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check166"] = module
    spec.loader.exec_module(module)
    return module


C166 = load_166()
C165, C163, C160, C159 = C166.C165, C166.C163, C166.C160, C166.C159
from openrapm.data.config import load_config  # noqa: E402
from openrapm.power_forecast import WEIGHTS_FILE, curve_multipliers  # noqa: E402

PACES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00)
CUTS = list(C166.KNOTS)
WITH_STATS = [cut for cut in CUTS if cut not in C166.NO_STATS]
N_STATS = len(C160.COLUMNS)
CURVE = len(CUTS)                      # where the curve's four numbers start, after a home edge a day
FIRST_STAT = CURVE + 4                 # offense level and extra, defense level and extra; then each early day's stats
WIDTH = FIRST_STAT + N_STATS * len(WITH_STATS)
CACHE = ROOT / "outputs" / "check172_days.pkl"


def read_days() -> tuple[dict, dict, dict]:
    """({day: its rows}, {day: {season: share}}, {knot: mean share}), kept on disk after the first read."""
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    cfg, within, wowy = load_config(), ROOT / "outputs" / "within", C159.load_wowy()
    tables = {s: C159.season_game_table(s, cfg) for s in C159.SEASONS}
    stints = {s: C159.season_stints_ids(s, cfg) for s in C159.SEASONS}
    teams = {s: C166.with_unlogged_players(C159.regular_game_teams(s, cfg), stints[s]) for s in C159.SEASONS}
    days, shares = {}, {}
    for name, folder in {**C166.KNOTS, **{name: test[0] for name, test in C166.TESTS.items()}}.items():
        days[name] = C166.knot_days(name, within, wowy, tables, stints, teams, folder)
        shares[name] = C165.season_shares(within, folder)
    mean = {cut: float(np.mean(list(shares[cut].values()))) for cut in CUTS}
    CACHE.write_bytes(pickle.dumps((days, shares, mean)))
    return days, shares, mean


def pair_of(name: str) -> tuple:
    """How a day's shares count the last 10 games, as the page does on it."""
    if name in C166.TESTS:
        return C166.TESTS[name][2]
    return C166.DOUBLED if name in C166.NO_STATS else C166.FLAT


class Joint:
    """The six days' games as one regression at one pace: each season's sums."""

    def __init__(self, days: dict, shares: dict, pace: float):
        self.a, self.b, self.yy, self.rows = {}, {}, {}, {}
        for season in C159.SEASONS:
            a, b, yy, rows = np.zeros((WIDTH, WIDTH)), np.zeros(WIDTH), 0.0, 0
            for k, cut in enumerate(CUTS):
                day = days[cut][pair_of(cut)]
                mask = day.masks[season]
                raw = day.x[mask, :C160.BASE] * day.spread[:C160.BASE]
                fade = np.exp(-shares[cut][int(season)] / pace)
                x = np.zeros((int(mask.sum()), WIDTH))
                x[:, k] = raw[:, 0]
                x[:, CURVE:FIRST_STAT] = np.column_stack(
                    [raw[:, 1], raw[:, 1] * fade, raw[:, 2], raw[:, 2] * fade])
                if cut in WITH_STATS:
                    start = FIRST_STAT + N_STATS * WITH_STATS.index(cut)
                    x[:, start:start + N_STATS] = day.x[mask, C160.BASE:]
                y = day.y[mask]
                a, b, yy, rows = a + x.T @ x, b + x.T @ y, yy + float(y @ y), rows + len(y)
            self.a[season], self.b[season], self.yy[season], self.rows[season] = a, b, yy, rows

    def fit(self, train: list, ridge: np.ndarray) -> np.ndarray:
        a, b = sum(self.a[s] for s in train), sum(self.b[s] for s in train)
        return np.linalg.solve(a + np.diag(ridge + 1e-9), b)

    def left_out(self, train: list, ridge: np.ndarray) -> float:
        """Squared error on each season of `train` from a fit on the rest of it, summed."""
        a, b, total = sum(self.a[s] for s in train), sum(self.b[s] for s in train), 0.0
        for s in train:
            beta = np.linalg.solve(a - self.a[s] + np.diag(ridge + 1e-9), b - self.b[s])
            total += self.yy[s] - 2 * beta @ self.b[s] + beta @ self.a[s] @ beta
        return float(total)


def ridge_of(days: dict, train: list) -> np.ndarray:
    """The penalty on every number: on each early day's stats the one check 166 picks there, none elsewhere."""
    out = np.zeros(WIDTH)
    for k, cut in enumerate(WITH_STATS):
        day = days[cut][pair_of(cut)]
        start = FIRST_STAT + N_STATS * k
        out[start:start + N_STATS] = C160.best_penalty(day, train, C163.ALL_STATS) * sum(day.rows[s] for s in train)
    return out


def fit_curve(joints: dict, days: dict, train: list) -> tuple[float, np.ndarray]:
    """(pace, the numbers) on `train`."""
    ridge = ridge_of(days, train)
    pace = min(joints, key=lambda p: joints[p].left_out(train, ridge))
    return pace, joints[pace].fit(train, ridge)


def curve_weights(pace: float, beta: np.ndarray, days: dict, mean: dict, share: float) -> pd.Series:
    """The home edge, multipliers and stats weights at `share`: the curve, and the line between days for the rest."""
    frames = {}
    for k, cut in enumerate(CUTS):
        weights = pd.Series(0.0, index=C166.NAMES)
        weights["home"] = beta[k]
        if cut in WITH_STATS:
            start = FIRST_STAT + N_STATS * WITH_STATS.index(cut)
            weights.iloc[C160.BASE:] = beta[start:start + N_STATS] / days[cut][pair_of(cut)].spread[C160.BASE:]
        frames[cut] = weights
    out, fade = C165.line(frames, mean, share), np.exp(-share / pace)
    level_o, extra_o, level_d, extra_d = beta[CURVE:FIRST_STAT]
    out["power_o"], out["power_d"] = level_o + extra_o * fade, level_d + extra_d * fade
    return out[C166.NAMES]


def readings(changes: pd.DataFrame) -> pd.DataFrame:
    """Each column's mean, z and seasons better, over all seasons and by era.  `changes` is indexed by season."""
    rows = []
    for column in changes:
        for era, (first, last) in {"all seasons": (1997, 2026), **C159.ERAS}.items():
            part = changes[column].loc[first:last]
            se = part.std(ddof=1) / np.sqrt(len(part))
            rows.append(dict(reading=column, era=era, change=part.mean(), se=se, z=part.mean() / se,
                             better=int((part < 0).sum()), seasons=len(part)))
    return pd.DataFrame(rows)


def weights_document(pace: float, beta: np.ndarray, days: dict, mean: dict) -> dict:
    """params/power_forecast.json: the curve, and each knot's home edge, stats weights and the curve's multipliers."""
    level_o, extra_o, level_d, extra_d = (float(value) for value in beta[CURVE:FIRST_STAT])
    curve = dict(pace=pace, offense=dict(level=level_o, extra=extra_o), defense=dict(level=level_d, extra=extra_d))
    knots = []
    for cut in CUTS:
        weights, share = curve_weights(pace, beta, days, mean, mean[cut]), round(mean[cut], 4)
        offense, defense = curve_multipliers(share, curve)
        knots.append(dict(share=share, day=cut, offense_multiplier=offense, defense_multiplier=defense,
                          home_edge=float(weights.home), stats={name: float(weights[name]) for name in C160.COLUMNS}))
    return dict(built_from=f"{C166.FAMILY}, the published shrink and prior scales (check 172)", curve=curve,
                knots=knots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the curve to params/power_forecast.json")
    args = parser.parse_args()
    started = time.time()
    days, shares, mean = read_days()
    print(f"read ({time.time() - started:.0f}s)", flush=True)
    joints = {pace: Joint(days, shares, pace) for pace in PACES}
    seasons = list(C159.SEASONS)
    names = [*C166.TESTS, *CUTS]
    arms = ("curve", "line", "five-day line")
    errors = {(arm, name): {} for arm in arms for name in names}
    paces, bounces, held_curves = [], [], []
    for season in seasons:
        train = [s for s in seasons if s != season]
        pace, beta = fit_curve(joints, days, train)
        paces.append(pace)
        knots = {cut: C166.raw_weights(cut, days[cut], train) for cut in CUTS}
        five = {cut: weights for cut, weights in knots.items() if cut != C166.SIXTH}
        bounces.append(knots["62.5%"].power_o - (knots["50%"].power_o + knots["75%"].power_o) / 2)
        held_curves.append([curve_weights(pace, beta, days, mean, mean[cut])[["power_o", "power_d"]] for cut in CUTS])
        for name in names:
            day, share = days[name][pair_of(name)], shares[name][int(season)]
            mask = day.masks[season]
            raw = day.x[mask] * day.spread
            for arm, weights in (("curve", curve_weights(pace, beta, days, mean, share)),
                                 ("line", C165.line(knots, mean, share)[C166.NAMES]),
                                 ("five-day line", C165.line(five, mean, share)[C166.NAMES])):
                errors[arm, name][season] = float(np.mean((day.y[mask] - raw @ weights.to_numpy(float)) ** 2))
    errors = pd.DataFrame(errors)
    tests = list(C166.TESTS)
    changes = pd.DataFrame({
        "RULE: curve less line, four test days": (errors["curve"][tests] - errors["line"][tests]).mean(axis=1),
        "curve less five-day line, four test days":
            (errors["curve"][tests] - errors["five-day line"][tests]).mean(axis=1),
        "curve less line, the six fitted days": (errors["curve"][CUTS] - errors["line"][CUTS]).mean(axis=1),
        **{f"curve less line, {name}": errors["curve"][name] - errors["line"][name] for name in names}})
    table = readings(changes)
    table.to_csv(ROOT / "outputs" / "csv" / "check172.csv", index=False)
    print(table.round(3).to_string(index=False), flush=True)
    print("mean squared error of a game on the line:", errors["line"].mean().round(1).to_dict(), flush=True)
    rule = table[table.reading.str.startswith("RULE")]
    print(f"\nthe rule: {'PASSES' if (rule.z <= 1.0).all() else 'FAILS'}", flush=True)
    bounce = np.array(bounces)
    se = np.sqrt((len(bounce) - 1) / len(bounce) * ((bounce - bounce.mean()) ** 2).sum())
    full = {cut: C166.raw_weights(cut, days[cut], seasons) for cut in CUTS}
    whole = full["62.5%"].power_o - (full["50%"].power_o + full["75%"].power_o) / 2
    print(f"the offense bounce {whole:+.3f}, standard error {se:.3f}, z {whole / se:+.2f}", flush=True)
    pace, beta = fit_curve(joints, days, seasons)
    print(f"\npace on all seasons {pace}, picked by held-out season {pd.Series(paces).value_counts().to_dict()}")
    print("offense level and extra, defense level and extra:", beta[CURVE:FIRST_STAT].round(3).tolist(), flush=True)
    held = np.array(held_curves, dtype=float)
    spread = np.sqrt((len(held) - 1) / len(held) * ((held - held.mean(axis=0)) ** 2).sum(axis=0))
    grid = [mean[cut] for cut in CUTS] + [0.175, 0.375, 0.4033, 0.5625, 0.6875, 0.9]
    rows = []
    for share in sorted(grid):
        curve, line = curve_weights(pace, beta, days, mean, share), C165.line(full, mean, share)
        rows.append(dict(share=share, offense_curve=curve.power_o, offense_line=line.power_o,
                         defense_curve=curve.power_d, defense_line=line.power_d))
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    print("curve's standard errors at the six days, offense and defense:", spread.round(3).tolist(), flush=True)
    knots = [dict(share=float(s), weights=curve_weights(pace, beta, days, mean, float(s)).to_dict())
             for s in np.arange(0.05, 1.0001, 0.025)]
    (ROOT / "outputs" / "check172_curve.json").write_text(json.dumps(knots, indent=1), encoding="utf-8")
    if args.write:
        document = weights_document(pace, beta, days, mean)
        (ROOT / WEIGHTS_FILE).write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {ROOT / WEIGHTS_FILE}", flush=True)
    print(f"done in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
