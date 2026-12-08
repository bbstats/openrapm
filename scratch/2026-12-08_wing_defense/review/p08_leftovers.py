"""Review probe 8: (1) the out-of-season slope under a null; (2) C4's height level with the attacking five's height
group free as well, on raw points; (3) paired differences for C1; (4) the late regimes' contrasts."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import wd  # noqa: E402
import p05_plain_raw_points as p05  # noqa: E402

from openrapm import prior_rapm  # noqa: E402
from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.designs import DesignCache  # noqa: E402
from openrapm.settings import PRODUCT  # noqa: E402

use_utf8()
wd.low_priority()
pd.set_option("display.width", 250)
OUT = "outputs/wing_defense/"
rng = np.random.default_rng(11)
THREE = ["steals_per100", "blocks_per100", "height_in"]


def line(v, label):
    v = pd.Series(v).dropna()
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    return dict(what=label, mean=v.mean(), se=se, t=v.mean() / se, median=v.median(), above0=int((v > 0).sum()), n=n)


# ---------------------------------------------------------------- (1) the out-of-season slope under a null
checks = pd.read_csv(OUT + "playoff_checks_seasons.csv")
d = checks[(checks.end == "defense") & (checks.what == "playoff difference") & (checks.together == "three")
           & (checks.rows == "all rows") & (checks.model == "playoffs own-team, time")]
b = d.pivot_table(index="season", columns="trait", values="value")[THREE].to_numpy()


def rebuilt(values: np.ndarray) -> np.ndarray:
    total = values.sum(axis=0)
    others = (total[None, :] - values) / (len(values) - 1)
    return (others * values).sum(axis=1) / (others * others).sum(axis=1)


real = rebuilt(b)
real_t = real.mean() / (real.std(ddof=1) / np.sqrt(len(real)))
draws = []
for _ in range(5000):
    s = rebuilt(b * rng.choice([-1.0, 1.0], size=(len(b), 1)))
    draws.append((s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), np.median(s), (s > 0).sum()))
draws = np.array(draws)
print("== (1) the out-of-season slope rebuilt from the per-season sizes; whole seasons' signs flipped at random as the null")
print(f"real: mean {real.mean():.2f}, t {real_t:.2f}, median {np.median(real):.2f}, above 0 {(real > 0).sum()}/30")
print(f"null: mean slope median {np.median(draws[:, 0]):+.2f}, share of draws with mean slope >= 0.5: {(draws[:, 0] >= 0.5).mean():.2f}, "
      f">= real: {(draws[:, 0] >= real.mean()).mean():.2f}; median of the seasons' median slope {np.median(draws[:, 2]):+.2f}; "
      f"seasons above 0: median {np.median(draws[:, 3]):.0f}, share of draws with >= {(real > 0).sum()}: {(draws[:, 3] >= (real > 0).sum()).mean():.4f}; "
      f"t: median {np.median(draws[:, 1]):+.2f}, share >= real t: {(draws[:, 1] >= real_t).mean():.4f}")

# ---------------------------------------------------------------- (3) paired differences for C1
p2 = pd.read_csv(OUT + "review/p02_seasons.csv")
p6 = pd.read_csv(OUT + "review/p06_seasons.csv")
p6[["target", "run", "model"]] = p6.key.str.split("|", expand=True)
rows = []
for trait in THREE[:2]:
    g = p2[p2.key == f"by height::{trait}"].pivot(index="season", columns="what", values="value")
    rows.append(line(g.short - g.tall, f"{trait}: lean inside the shortest third minus inside the tallest third"))
for trait in THREE:
    get = lambda target: p6[(p6.target == target) & (p6.run == "width free") & (p6.model == trait) & (p6.what == "line")].set_index("season").value
    rows.append(line(get("as scored") - get("shipped target"), f"{trait}: all-stint lean, as scored minus on the shipped target"))
    rows.append(line(get("as scored") - get("threes at expected"), f"{trait}: all-stint lean, as scored minus threes at expected"))
print("\n== (3) C1, paired by season")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------------------------------------------------------------- (4) the late regimes' contrasts
rows = []
for target in ("as scored", "shipped target"):
    for what in ("late", "late, defense not trailing", "late, defense trailing"):
        parts = [p6[(p6.target == target) & (p6.run == "width free") & (p6.model == trait) & (p6.what == what)].set_index("season").value
                 for trait in THREE]
        rows.append(line(parts[0] - parts[1] - parts[2], f"{target} | {what}: steals - blocks - height (one-trait fits)"))
print("\n== (4) C5, the same contrast as the playoffs, late and close")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------------------------------------------------------------- (2) C4 with the attacking five's group free too
cache = DesignCache(wd.config(), keep=1)
panel = wd.panel()
defence = panel[panel.side == "D"]
levels, started = [], time.time()
with one_thread():
    for season in range(1997, 2027):
        design = cache.season(season, "pts")
        rows_d = defence[defence.season == season].set_index("player_id")
        rows_d = rows_d[rows_d.possessions > 0]
        by_height = p05.thirds(rows_d.height_in + 1e-6 * rows_d.weight_lb, rows_d.possessions, p05.HEIGHT_GROUPS)
        flag = {player: 1.0 for player, group in by_height.items() if group == "tallest third"}
        alone = prior_rapm.fit(design, {}, flag, PRODUCT.ridge.penalty)
        both = prior_rapm.fit(design, flag, flag, PRODUCT.ridge.penalty)
        levels.append(dict(season=season, alone=float(alone.prior_scale[1]), with_offense_flag=float(both.prior_scale[1]),
                           offense_flag=float(both.prior_scale[0])))
levels = pd.DataFrame(levels).set_index("season")
print(f"\n== (2) C4 on raw points: the tallest third's level on defense (points allowed per player), alone and with the same "
      f"flag free on the attacking five ({time.time() - started:.0f}s)")
print(pd.DataFrame([line(levels.alone, "defense flag alone"), line(levels.with_offense_flag, "defense flag, offense flag beside it"),
                    line(levels.offense_flag, "the offense flag (points scored per tallest-third attacker)")]).round(3).to_string(index=False))
