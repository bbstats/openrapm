"""Review probe 2: the playoff contrast (steals - blocks - height, inside each playoff team, playing time's own
playoff slope) split and attacked; the late read split by who trails; the all-stint leans inside groups.
One process, one thread.  Writes outputs/wing_defense/review/p02_seasons.csv."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

THREE = ("steals_per100", "blocks_per100", "height_in")
ENDS = (("offense", "o"), ("defense", "d"))
KEY = ("shipped", "width free")
REVIEW = wd.OUT / "review"


def season_maps(stints: pd.DataFrame) -> tuple:
    """(round of a playoff game, its number inside its series) from the order of each team's opponents."""
    po = stints[stints.playoffs == 1]
    games = po.drop_duplicates("game_id")[["game_id", "team_off", "team_def"]].sort_values("game_id")
    order, rnd, num, seen = {}, {}, {}, {}
    for gid, a, b in games.itertuples(index=False):
        if not gid.startswith("004"):
            rnd[gid], num[gid] = 0, 1
            continue
        for x, y in ((a, b), (b, a)):
            if y not in order.setdefault(x, []):
                order[x].append(y)
        rnd[gid] = order[a].index(b) + 1
        pair = frozenset((a, b))
        seen[pair] = seen.get(pair, 0) + 1
        num[gid] = seen[pair]
    return rnd, num


def wmedian(values: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(values)
    cum = np.cumsum(w[order]) / w.sum()
    return float(values[order][np.searchsorted(cum, 0.5)])


def thirds(values: np.ndarray, poss: np.ndarray) -> tuple:
    ok = np.isfinite(values) & (poss > 0)
    order = np.argsort(values[ok], kind="stable")
    share = np.cumsum(poss[ok][order]) / poss[ok].sum()
    index = np.flatnonzero(ok)[order]
    short, mid, tall = (np.zeros(len(values), dtype=bool) for _ in range(3))
    short[index[share <= 1 / 3]] = True
    tall[index[share > 2 / 3]] = True
    mid[index[(share > 1 / 3) & (share <= 2 / 3)]] = True
    return short, mid, tall


def top_share(values: np.ndarray, poss: np.ndarray, share: float) -> np.ndarray:
    ok = np.isfinite(values) & (poss > 0)
    order = np.argsort(-values[ok], kind="stable")
    cum = np.cumsum(poss[ok][order]) / poss[ok].sum()
    flag = np.zeros(len(values))
    flag[np.flatnonzero(ok)[order][cum <= share]] = 1.0
    return flag


class Builder:
    def __init__(self, data, teams, rnd, num):
        self.data, self.teams, self.rnd, self.num = data, teams, rnd, num
        pooled = pd.concat([f.stints[["playoffs", "w", "playing_time", "playing_time_def"]] for f in data.folds])
        po = pooled[pooled.playoffs == 1]
        self.q_def = wmedian(po.playing_time_def.to_numpy(float), po.w.to_numpy(float))
        self.q_off = wmedian(po.playing_time.to_numpy(float), po.w.to_numpy(float))
        self.levels = [f"po_{side}.{team}" for team in teams for side in ("def", "off")]
        self.base = [f"{t}|{end}" for t in THREE for end, _ in ENDS] + [f"{t}.x.po|{end}" for t in THREE for end, _ in ENDS] \
            + ["po.sum_off", "po.sum_def"]
        self.time = ["po.time_off", "po.time_def"]
        self.own = self.base + self.levels + self.time

    def core(self, fold) -> tuple:
        g = fold.stints
        raw = fold.players[list(THREE)].to_numpy(float)
        z = lean.standardize(raw, fold.poss)
        po = g.playoffs.to_numpy(float)
        out, sums = {}, {}
        for end, p in ENDS:
            sums[end] = lean.lineup_sum(z, fold.where[p])
            for j, t in enumerate(THREE):
                out[f"{t}|{end}"] = sums[end][:, j]
                out[f"{t}.x.po|{end}"] = sums[end][:, j] * po
        out["po.sum_off"], out["po.sum_def"] = po * g.rating_sum_off.to_numpy(float), po * g.rating_sum_def.to_numpy(float)
        out["po.time_off"], out["po.time_def"] = po * g.playing_time.to_numpy(float), po * g.playing_time_def.to_numpy(float)
        for team in self.teams:
            out[f"po_def.{team}"] = po * (g.team_def == team).to_numpy(float)
            out[f"po_off.{team}"] = po * (g.team_off == team).to_numpy(float)
        return out, sums, po, z, raw

    # ---------------------------------------------------------------- call A: the playoff difference split
    def splits(self, k, fold):
        out, sums, po, _, _ = self.core(fold)
        g = fold.stints
        flags = {"later_round": (g.game_id.map(self.rnd).fillna(0).to_numpy() >= 2).astype(float),
                 "def_home": (g.is_home_off.to_numpy() == 0).astype(float),
                 "game3plus": (g.game_id.map(self.num).fillna(0).to_numpy() >= 3).astype(float),
                 "starter_five": (g.playing_time_def.to_numpy(float) >= self.q_def).astype(float)}
        for name, flag in flags.items():
            for end, _ in ENDS:
                for j, t in enumerate(THREE):
                    out[f"{t}.x.po.{name}|{end}"] = sums[end][:, j] * po * flag
        return out

    def split_models(self) -> dict:
        models = {"own": self.own, "plain": self.base}
        for name in ("later_round", "def_home", "game3plus", "starter_five"):
            models[f"split:{name}"] = self.own + [f"{t}.x.po.{name}|{end}" for t in THREE for end, _ in ENDS]
        return models

    # ---------------------------------------------------------------- call B: other levels, other shapes
    def shapes(self, k, fold):
        out, sums, po, z, _ = self.core(fold)
        g, w = fold.stints, fold.w
        pairs = g.team_def.astype(str) + "_" + g.team_off.astype(str)
        for pair in self.pairs:
            out[f"pair.{pair}"] = po * (pairs == pair).to_numpy(float)
        time_of = {"offense": g.playing_time.to_numpy(float), "defense": g.playing_time_def.to_numpy(float)}
        clipped = np.clip(z, -2.0, 2.0)
        for end, p in ENDS:
            centred = time_of[end] - np.average(time_of[end], weights=w)
            sums_c = lean.lineup_sum(clipped, fold.where[p])
            for j, t in enumerate(THREE):
                out[f"{t}.x.time|{end}"] = sums[end][:, j] * centred
                out[f"{t}.clip|{end}"] = sums_c[:, j]
                out[f"{t}.clip.x.po|{end}"] = sums_c[:, j] * po
        return out

    def shape_models(self) -> dict:
        clip = [f"{t}.clip|{end}" for t in THREE for end, _ in ENDS] + [f"{t}.clip.x.po|{end}" for t in THREE for end, _ in ENDS] \
            + ["po.sum_off", "po.sum_def"] + self.levels + self.time
        return {"pair levels": self.base + [f"pair.{pair}" for pair in self.pairs] + self.time,
                "time interaction": self.own + [f"{t}.x.time|{end}" for t in THREE for end, _ in ENDS],
                "clipped": clip}

    # ---------------------------------------------------------------- call C: starter-heavy fives in the regular season
    def rotation(self, k, fold):
        out, sums, po, _, _ = self.core(fold)
        g = fold.stints
        rot = ((po == 0) & g.team_def.isin(self.teams).to_numpy() & g.team_off.isin(self.teams).to_numpy()
               & (g.playing_time_def.to_numpy(float) >= self.q_def) & (g.playing_time.to_numpy(float) >= self.q_off)).astype(float)
        for end, _ in ENDS:
            for j, t in enumerate(THREE):
                out[f"{t}.x.rot|{end}"] = sums[end][:, j] * rot
        out["rot.flag"] = rot
        out["rot.sum_off"], out["rot.sum_def"] = rot * g.rating_sum_off.to_numpy(float), rot * g.rating_sum_def.to_numpy(float)
        out["rot.time_off"], out["rot.time_def"] = rot * g.playing_time.to_numpy(float), rot * g.playing_time_def.to_numpy(float)
        for team in self.teams:
            out[f"rot_def.{team}"] = rot * (g.team_def == team).to_numpy(float)
            out[f"rot_off.{team}"] = rot * (g.team_off == team).to_numpy(float)
        self.rot_share.append((float((fold.w * rot).sum()), float(fold.w.sum())))
        return out

    def rotation_models(self) -> dict:
        extra = [f"{t}.x.rot|{end}" for t in THREE for end, _ in ENDS] + ["rot.flag", "rot.sum_off", "rot.sum_def",
                                                                         "rot.time_off", "rot.time_def"]
        return {"rotation placebo": self.own + extra + [f"rot_{side}.{team}" for team in self.teams for side in ("def", "off")]}

    # ---------------------------------------------------------------- calls D: one team's defense taken out
    def without(self, batch):
        def columns(k, fold):
            out, sums, po, _, _ = self.core(fold)
            g = fold.stints
            for team in batch:
                flag = po * (g.team_def == team).to_numpy(float)
                for end, _ in ENDS:
                    for j, t in enumerate(THREE):
                        out[f"{t}.x.po.T{team}|{end}"] = sums[end][:, j] * flag
            return out
        return columns

    def without_models(self, batch) -> dict:
        return {f"without:{team}": self.own + [f"{t}.x.po.T{team}|{end}" for t in THREE for end, _ in ENDS] for team in batch}

    # ---------------------------------------------------------------- call F: late split, leans inside groups
    def groups(self, k, fold):
        g, w = fold.stints, fold.w
        raw = fold.players[list(THREE)].to_numpy(float)
        z = lean.standardize(raw, fold.poss)
        out = {}
        late = ((g.period >= 4) & (g.start_clock <= 300) & (g.margin_h.abs() <= 5)).to_numpy(float)
        def_margin = -g.margin_h.to_numpy(float) * (2 * g.is_home_off.to_numpy(float) - 1)
        trail = late * (def_margin < 0)
        short, mid, tall = thirds(raw[:, 2], fold.poss)
        order = np.argsort(-fold.poss, kind="stable")
        cum = np.cumsum(fold.poss[order]) / fold.poss.sum()
        high = np.zeros(len(fold.poss), dtype=bool)
        high[order[cum <= 0.5]] = True
        members = {"short": short, "mid": mid, "tall": tall, "high": high, "low": ~high}
        inside = {name: lean.standardize(raw, fold.poss, member) for name, member in members.items()}
        tops = np.column_stack([top_share(raw[:, j], fold.poss, 0.10) for j in range(2)])
        for end, p in ENDS:
            sums = lean.lineup_sum(z, fold.where[p])
            for j, t in enumerate(THREE):
                out[f"{t}|{end}"] = sums[:, j]
                out[f"{t}.x.late|{end}"] = sums[:, j] * late
                out[f"{t}.x.trail|{end}"] = sums[:, j] * trail
            for name, member in members.items():
                s = lean.lineup_sum(inside[name], fold.where[p])
                out[f"count.{name}|{end}"] = lean.lineup_sum(member.astype(float)[:, None], fold.where[p])[:, 0]
                for j, t in enumerate(THREE[:2]):
                    out[f"{t}.in.{name}|{end}"] = s[:, j]
            top = lean.lineup_sum(tops, fold.where[p])
            for j, t in enumerate(THREE[:2]):
                out[f"{t}.top|{end}"] = top[:, j]
        out["late.flag"], out["trail.flag"] = late, trail
        for name, flag in (("late", late), ("trail", trail)):
            out[f"{name}.sum_off"], out[f"{name}.sum_def"] = flag * g.rating_sum_off.to_numpy(float), flag * g.rating_sum_def.to_numpy(float)
        self.late_share.append((float((w * late).sum()), float((w * trail).sum()), float(w.sum())))
        return out

    def group_models(self) -> dict:
        ends = [end for end, _ in ENDS]
        models = {}
        for t in THREE:
            line = [f"{t}|{end}" for end in ends]
            late = line + [f"{t}.x.late|{end}" for end in ends] + ["late.sum_off", "late.sum_def", "late.flag"]
            models[f"line::{t}"] = line
            models[f"late::{t}"] = late
            models[f"late split::{t}"] = late + [f"{t}.x.trail|{end}" for end in ends] + ["trail.flag", "trail.sum_off", "trail.sum_def"]
        for t in THREE[:2]:
            models[f"by height::{t}"] = [f"{t}.in.{name}|{end}" for name in ("short", "mid", "tall") for end in ends] \
                + [f"count.{name}|{end}" for name in ("short", "tall") for end in ends]
            models[f"by minutes::{t}"] = [f"{t}.in.{name}|{end}" for name in ("high", "low") for end in ends] \
                + [f"count.high|{end}" for end in ends]
            models[f"top tenth::{t}"] = [f"{t}|{end}" for end in ends] + [f"{t}.top|{end}" for end in ends]
        return models


def contrast(fits, model: str, suffix: str = ".x.po", plus: str | None = None) -> dict:
    """The reported defense differences (minus the coefficient) and their contrast; with `plus`, the coefficient of
    that column added first (the split's other part)."""
    values = {}
    for t in THREE:
        coef = fits[(*KEY, model, f"{t}{suffix}|defense")]
        if plus:
            coef += fits[(*KEY, model, f"{t}{plus}|defense")]
        values[t] = -coef
    values["contrast"] = values[THREE[0]] - values[THREE[1]] - values[THREE[2]]
    return values


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=1997)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    started, rows = time.time(), []

    def keep(season, key, values):
        for name, value in values.items():
            rows.append(dict(season=season, key=key, what=name, value=float(value)))

    with one_thread():
        for season in range(args.first, args.last + 1):
            data = lean.load_season(season, THREE)
            pooled = pd.concat([f.stints[["game_id", "team_off", "team_def", "playoffs", "w"]] for f in data.folds])
            po = pooled[pooled.playoffs == 1]
            teams = sorted(set(po.team_def) | set(po.team_off))
            rnd, num = season_maps(pooled)
            digit = {g: int(g[7]) for g in rnd if g.startswith("004") and g[5:7] == "00" and g[7] in "1234" and season >= 2002}
            agree = np.mean([rnd[g] == d for g, d in digit.items()]) if digit else np.nan
            b = Builder(data, teams, rnd, num)
            b.pairs = sorted(set(po.team_def.astype(str) + "_" + po.team_off.astype(str)))
            b.rot_share, b.late_share = [], []
            # A
            fits = data.fit(b.splits, b.split_models(), runs=("width free",))
            keep(season, "own", contrast(fits, "own"))
            keep(season, "plain", contrast(fits, "plain"))
            for name in ("later_round", "def_home", "game3plus", "starter_five"):
                keep(season, f"{name}:no", contrast(fits, f"split:{name}"))
                keep(season, f"{name}:yes", contrast(fits, f"split:{name}", plus=f".x.po.{name}"))
            # B
            fits = data.fit(b.shapes, b.shape_models(), runs=("width free",))
            keep(season, "pair levels", contrast(fits, "pair levels"))
            keep(season, "time interaction", contrast(fits, "time interaction"))
            keep(season, "clipped", contrast(fits, "clipped", suffix=".clip.x.po"))
            # C
            fits = data.fit(b.rotation, b.rotation_models(), runs=("width free",))
            keep(season, "rotation placebo", contrast(fits, "rotation placebo", suffix=".x.rot"))
            keep(season, "own beside rotation placebo", contrast(fits, "rotation placebo"))
            keep(season, "share", {"rotation placebo": sum(a for a, _ in b.rot_share) / sum(t for _, t in b.rot_share)})
            # D
            for start in range(0, len(teams), 8):
                batch = teams[start:start + 8]
                fits = data.fit(b.without(batch), b.without_models(batch), runs=("width free",))
                for team in batch:
                    keep(season, f"without:{team}", contrast(fits, f"without:{team}"))
            # F
            fits = data.fit(b.groups, b.group_models(), runs=("width free",))
            for t in THREE:
                keep(season, f"line::{t}", {"defense": -fits[(*KEY, f"line::{t}", f"{t}|defense")]})
                keep(season, f"late::{t}", {"defense": -fits[(*KEY, f"late::{t}", f"{t}.x.late|defense")]})
                not_trailing = -fits[(*KEY, f"late split::{t}", f"{t}.x.late|defense")]
                keep(season, f"late split::{t}", {"defense not trailing": not_trailing, "defense trailing": not_trailing
                                                 - fits[(*KEY, f"late split::{t}", f"{t}.x.trail|defense")]})
            for t in THREE[:2]:
                keep(season, f"by height::{t}", {name: -fits[(*KEY, f"by height::{t}", f"{t}.in.{name}|defense")]
                                                 for name in ("short", "mid", "tall")})
                keep(season, f"by minutes::{t}", {name: -fits[(*KEY, f"by minutes::{t}", f"{t}.in.{name}|defense")]
                                                  for name in ("high", "low")})
                keep(season, f"top tenth::{t}", {"line": -fits[(*KEY, f"top tenth::{t}", f"{t}|defense")],
                                                 "top tenth, each player": -fits[(*KEY, f"top tenth::{t}", f"{t}.top|defense")]})
            late, trail, total = (sum(x[i] for x in b.late_share) for i in range(3))
            keep(season, "share", {"late": late / total, "late, defense trailing": trail / total, "round agrees with id": agree,
                                   "playoff possessions": float(po.w.sum()) / 3,
                                   "round 2+ share": float(po.w[po.game_id.map(rnd) >= 2].sum() / po.w.sum()),
                                   "game 3+ share": float(po.w[po.game_id.map(num) >= 3].sum() / po.w.sum())})
            print(f"  {season}: {len(teams)} playoff teams ({time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    REVIEW.mkdir(parents=True, exist_ok=True)
    table.to_csv(REVIEW / "p02_seasons.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
