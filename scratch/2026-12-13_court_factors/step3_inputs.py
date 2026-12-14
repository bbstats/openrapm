"""Step 3, first read: how far the arena correction moves Box Adj's zone inputs as the line reads them.

Read-only.  Per regular season 1997-2026: each arena-season's made and missed shots per zone are refitted as shares of
the season's made and missed twos (rim, short mid, long mid) and threes (long three), with court_factors.py's model,
shrunk the same way.  Every stint at that arena, both teams, has its zone counts scaled by exp(-arena effect),
renormalized so the arena-season's made and missed twos and threes keep their totals.  Then the ten zone rates, on and
off, on both ends, are built from the raw and the corrected stints with second_prior.team_rate_numbers, and moved so
each team's possession-weighted total is 0 (rating_line.team_free), which is how the line reads every input but the
box-score prior.  Reported: the movement's spread over the input's own spread, among players of 500+ possessions.

The factors here are fitted on all of a season's games, held-back ones included; zone shares are not outcomes, but a
build would fit them on each fold's games.

    python scratch/2026-12-13_court_factors/step3_inputs.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import court_factors as cf  # noqa: E402

from openrapm import rating_line, second_prior, swap_test  # noqa: E402
from openrapm.data.config import load_config  # noqa: E402
from openrapm.data.stints import load_season_stints  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
TWO = ["rim", "smid", "lmid"]
SEASONS = [int(a) for a in sys.argv[1:]] or range(1997, 2027)


def factors(season: int) -> pd.DataFrame:
    """arena x (zone, made/missed) -> multiplier on the logged count, totals kept per arena-season."""
    g = cf.team_games(season)
    g["fg2x"] = g.fg2a - g.fg2m
    g["fg3x"] = g.fg3a - g.fg3m
    for z in [*TWO, "lthr"]:
        g[f"x_{z}"] = g[f"fga_{z}"] - g[f"fgm_{z}"]
    g["fgm_zthr"], g["x_zthr"] = g.fg3m - g.fgm_lthr, g.fg3x - g.x_lthr
    specs = {("rim", "m"): ("fgm_rim", "fg2m"), ("smid", "m"): ("fgm_smid", "fg2m"), ("lmid", "m"): ("fgm_lmid", "fg2m"),
             ("rim", "x"): ("x_rim", "fg2x"), ("smid", "x"): ("x_smid", "fg2x"), ("lmid", "x"): ("x_lmid", "fg2x"),
             ("lthr", "m"): ("fgm_lthr", "fg3m"), ("lthr", "x"): ("x_lthr", "fg3x")}
    post = {}
    for key, (succ, trials) in specs.items():
        r = cf.shrink(cf.fit(g, succ, trials))
        post[key] = r.set_index("arena").posterior
    at = g.groupby("arena").sum(numeric_only=True)
    out = pd.DataFrame(index=at.index)
    def moved(count, total, effect):
        """the multiplier taking the arena-season's logged share to the share with its arena effect removed"""
        p = (count / total.where(total > 0, 1.0)).clip(1e-6, 1 - 1e-6)
        q = 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - effect.reindex(p.index).fillna(0.0))))
        return q / p

    for kind, col in (("m", "fgm_{}"), ("x", "x_{}")):
        raw = {z: at[col.format(z)] for z in TWO}
        total = sum(raw.values())
        k = {z: moved(raw[z], total, post[(z, kind)]) for z in TWO}
        norm = total / sum(k[z] * raw[z] for z in TWO)
        for z in TWO:
            out[f"{z}_{kind}"] = k[z] * norm
        lthr = at[col.format("lthr")]
        zthr = at[col.format("zthr")]
        kl = moved(lthr, lthr + zthr, post[("lthr", kind)])
        out[f"lthr_{kind}"] = kl
        out[f"zthr_{kind}"] = (lthr + zthr - kl * lthr) / zthr.where(zthr > 0, 1.0)
    return out


def corrected(stints: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    s = stints.copy()
    arena = s.home_team_id.where(~s.neutral.fillna(False).astype(bool))
    for side in "ha":
        for z in [*TWO, "lthr"]:
            m, a = s[f"fgm_{z}_{side}"].astype(float), s[f"fga_{z}_{side}"].astype(float)
            km = arena.map(f[f"{z}_m"]).fillna(1.0)
            kx = arena.map(f[f"{z}_x"]).fillna(1.0)
            s[f"fgm_{z}_{side}"], s[f"fga_{z}_{side}"] = m * km, m * km + (a - m) * kx
        # threes: the total stays, only the long part moves (fga_thr is all threes)
        s[f"fga_mid_{side}"] = s[f"fga_smid_{side}"] + s[f"fga_lmid_{side}"]
        s[f"fgm_mid_{side}"] = s[f"fgm_smid_{side}"] + s[f"fgm_lmid_{side}"]
    return s


def team_free_rates(rows: pd.DataFrame) -> dict:
    rates = second_prior.team_rate_numbers(rows)
    out = {}
    for side in ("O", "D"):
        table = rates[side][second_prior.ZONE_RATES]
        poss = second_prior.team_possessions(rows, side)
        ids, moved = rating_line.team_free(table.to_numpy(float), table.index.to_numpy(), poss)
        weight = poss.groupby("player_id").poss.sum().reindex(ids).to_numpy()
        out[side] = (pd.DataFrame(moved, index=ids, columns=second_prior.ZONE_RATES), weight)
    return out


def main() -> int:
    cfg = load_config()
    columns = [*swap_test.STINT_COLUMNS, *swap_test.TEAM_COUNT_COLUMNS, *swap_test.ZONE_COUNT_COLUMNS]
    rows_out = []
    for season in SEASONS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = factors(season)
        stints = load_season_stints(season, cfg, columns, ("RS",))
        margin = float(cfg.get("margin_clip", 25))
        raw = team_free_rates(swap_test.season_rows(stints, margin_clip=margin))
        fixed = team_free_rates(swap_test.season_rows(corrected(stints, f), margin_clip=margin))
        for side in ("O", "D"):
            a, w = raw[side]
            b, _ = fixed[side]
            keep = w >= 500
            for name in second_prior.ZONE_RATES:
                x, y = a[name].to_numpy()[keep], b[name].to_numpy()[keep]
                rows_out.append(dict(season=season, side=side, input=name, sd_input=x.std(),
                                     sd_move=(y - x).std(), move_over_input=(y - x).std() / max(x.std(), 1e-12),
                                     corr=np.corrcoef(x, y)[0, 1]))
        print(f"  {season}", flush=True)
    t = pd.DataFrame(rows_out)
    t.to_csv(OUT / "step3_inputs.csv", index=False)
    pd.set_option("display.width", 200)
    t["era"] = pd.cut(t.season, [1996, 2006, 2016, 2026], labels=["1997-2006", "2007-2016", "2017-2026"])
    print("\nmovement of each team-free zone input over its own spread, players of 500+ possessions, era median")
    print(t.pivot_table(index=["side", "input"], columns="era", values="move_over_input", aggfunc="median",
                        observed=True).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
