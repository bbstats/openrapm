"""The tail read (notes/DECISIONS.md, "The wing defense problem", added 2026-12-08 10:05 AM): a flag for the heaviest
assignments in place of read 1's line, and reads 3 and 4 inside the perimeter defenders alone.

Among the defenders who guard the small or the middle (09's groups), the top fifth and the top tenth of the fold's
possessions by each trait (the self-creation of the attackers guarded; the top-creator share; both padded, both from
the fold's fit games).  The count of flagged defenders on the floor stands where read 1 has the summed trait, with the
group levels (guards the small, guards the big) free beside it.

  fifth, tenth          the flag's lean on every held-back stint
  <setting> fifth       the top fifth's lean free to differ in the setting (playoffs; late and close; the attacking
                        five holds its top creator), the group levels free to differ in the setting too, so the
                        difference is against the other perimeter defenders in that setting and not against big men
  <setting> line        the same with the trait as a line, standardized among the perimeter defenders
  <setting> groups      the group levels' own difference in the setting, nothing else beside them

Positive: the games say those players are better than their ratings; points per 100 for one flagged defender on the
floor (a flag), for one standard deviation of one perimeter defender (a line), for one player of the group (a group).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/18_tail_lean.py [--draws=100] [--first=2018 --last=2026]

Writes outputs/wing_defense/tail_lean/real_<season>.parquet and null_<season>.parquet (a season on disk is skipped);
--summary prints the tables from what is on disk; --folder names another output folder (a test run).
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

spec = importlib.util.spec_from_file_location("matchup_lean", HERE / "09_matchup_lean.py")
m09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m09)

TRAITS = ("attackers_guarded_self_creation_per100", m09.SHARE)
TAILS = (("fifth", 0.2), ("tenth", 0.1))
SETTINGS = m09.SETTINGS
SEED = m09.SEED
ENDS = ("offense", "defense")


def top_share(values: np.ndarray, poss: np.ndarray, member: np.ndarray, share: float) -> np.ndarray:
    """1 for the members who hold the top `share` of the members' possessions by value, 0 for everyone else."""
    ok = member & np.isfinite(values) & (poss > 0)
    order = np.argsort(-values[ok], kind="stable")
    held = np.cumsum(poss[ok][order]) / poss[ok].sum()
    flag = np.zeros(len(values))
    flag[np.flatnonzero(ok)[order][held <= share]] = 1.0
    return flag


def playoff_teams(folds: list) -> list:
    teams = set()
    for fold in folds:
        g = fold.stints[fold.stints.playoffs == 1]
        teams |= set(g.team_def) | set(g.team_off)
    return sorted(teams)


def columns_from(values_of_fold, fixed: list, teams: list):
    def columns(k, fold):
        raw = values_of_fold(k, fold)                       # players x TRAITS
        keep = fixed[k]
        z = lean.standardize(raw, fold.poss, keep["perimeter"])
        flags = np.column_stack([top_share(raw[:, j], fold.poss, keep["perimeter"], share)
                                 for j in range(len(TRAITS)) for _, share in TAILS])
        groups = np.column_stack([keep["small"], keep["big"]])
        out = {}
        for end, p in lean.ENDS:
            where = fold.where[p]
            line, count, group = (lean.lineup_sum(v, where) for v in (z, flags, groups))
            out[f"small|{end}"], out[f"big|{end}"] = group[:, 0], group[:, 1]
            for setting in SETTINGS:
                inside = keep["settings"][setting]
                out[f"small.x.{setting}|{end}"], out[f"big.x.{setting}|{end}"] = group[:, 0] * inside, group[:, 1] * inside
            for j, trait in enumerate(TRAITS):
                out[f"{trait}.line|{end}"] = line[:, j]
                for t, (tail, _) in enumerate(TAILS):
                    out[f"{trait}.{tail}|{end}"] = count[:, j * len(TAILS) + t]
                for setting in SETTINGS:
                    inside = keep["settings"][setting]
                    out[f"{trait}.line.x.{setting}|{end}"] = line[:, j] * inside
                    out[f"{trait}.fifth.x.{setting}|{end}"] = count[:, j * len(TAILS)] * inside
        for setting in SETTINGS:
            flag = keep["settings"][setting]
            out[f"{setting}.flag"] = flag
            out[f"{setting}.sum_off"], out[f"{setting}.sum_def"] = flag * keep["sum_off"], flag * keep["sum_def"]
            out[f"{setting}.time_off"], out[f"{setting}.time_def"] = flag * keep["time_off"], flag * keep["time_def"]
        playoffs = keep["settings"]["playoffs"]
        for team in teams:
            out[f"po_def.{team}"] = playoffs * (fold.stints.team_def == team).to_numpy(float)
            out[f"po_off.{team}"] = playoffs * (fold.stints.team_off == team).to_numpy(float)
        return out
    return columns


def models(teams: list, with_groups: bool = True) -> dict:
    """`with_groups`: the groups' own model too; it holds no trait, so a shuffled copy has nothing to say about it.
    The playoff fits come twice: as registered, and ("playoffs own-team") with each playoff team's own playoff level
    free on both ends, so the difference is read inside a team's playoff lineups and not between teams that did
    better or worse in the playoffs than their ratings."""
    out = {}
    groups = [f"{g}|{end}" for g in ("small", "big") for end in ENDS]
    for setting in SETTINGS:
        # the playoffs' own level is one of the team levels fitted out of every column
        # the setting's own slopes for the rating sums and for playing time (the second after the audit, see 09)
        extra = [f"{setting}.sum_off", f"{setting}.sum_def", f"{setting}.time_off", f"{setting}.time_def"]
        if setting != "playoffs":
            extra.append(f"{setting}.flag")
        shifted = groups + [f"{g}.x.{setting}|{end}" for g in ("small", "big") for end in ENDS] + extra
        versions = [(setting, shifted)]
        if setting == "playoffs":
            versions.append(("playoffs own-team", shifted + [f"po_{side}.{team}" for team in teams
                                                             for side in ("def", "off")]))
        for label, beside in versions:
            if with_groups:
                out[f"{label} groups::height guarded"] = beside
            for trait in TRAITS:
                for kind in ("fifth", "line"):
                    out[f"{label} {kind}::{trait}"] = [f"{trait}.{kind}|{end}" for end in ENDS] \
                        + [f"{trait}.{kind}.x.{setting}|{end}" for end in ENDS] + beside
    for trait in TRAITS:
        for tail, _ in TAILS:
            out[f"{tail}::{trait}"] = [f"{trait}.{tail}|{end}" for end in ENDS] + groups
    return out


def run_seasons(seasons, draws: int, out: Path) -> None:
    started = time.time()
    ready = [s for s in seasons if (lean.FOLD_TRAITS / f"{s}.parquet").exists()]
    careers = lean.Careers(lean.career_tables(ready, (), True), TRAITS)
    permutations = careers.permutations(draws, SEED)
    print(f"careers of {len(careers.players):,} players over {len(ready)} seasons ({time.time() - started:.0f}s)",
          flush=True)
    for season in ready:
        if (out / f"real_{season}.parquet").exists() and (out / f"null_{season}.parquet").exists():
            print(f"  {season}: on disk", flush=True)
            continue
        data = lean.load_season(season, (), with_matchups=True)
        fixed = [m09.fixed_of(fold) for fold in data.folds]
        teams = playoff_teams(data.folds)
        real = columns_from(lambda k, fold: fold.players[list(TRAITS)].to_numpy(float), fixed, teams)
        pd.DataFrame(m09.signed(data.fit(real, models(teams)), season=season)).to_parquet(
            out / f"real_{season}.parquet", index=False)
        held = [np.average(real(k, f)[f"{TRAITS[0]}.{tail}|defense"], weights=f.w)
                for k, f in enumerate(data.folds) for tail, _ in TAILS]
        players = np.unique(np.concatenate([f.ids for f in data.folds]))
        null = []
        for draw, permutation in enumerate(permutations):
            donated = careers.donated(permutation, players, season)
            shuffled = columns_from(lambda k, fold: donated.reindex(fold.ids).to_numpy(float), fixed, teams)
            null += m09.signed(data.fit(shuffled, models(teams, False)), season=season, draw=draw)
        pd.DataFrame(null).to_parquet(out / f"null_{season}.parquet", index=False)
        print(f"  {season}: done; flagged defenders on the floor, top fifth {np.mean(held[0::2]):.2f}, top tenth "
              f"{np.mean(held[1::2]):.2f} ({time.time() - started:.0f}s)", flush=True)


def summary(out: Path) -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 500)
    real = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("real_*.parquet"))], ignore_index=True)
    nulls = sorted(out.glob("null_*.parquet"))
    null = pd.concat([pd.read_parquet(p) for p in nulls], ignore_index=True) if nulls else None
    table = lean.summarize(real, null, ["stage", "run", "model", "trait", "what", "end"])
    table.to_csv(wd.OUT / f"{out.name}_summary.csv", index=False)
    real.to_csv(wd.OUT / f"{out.name}_seasons.csv", index=False)
    print(f"seasons: {sorted(real.season.unique())}")
    defense = table[table.end == "defense"].drop(columns=["end", "stage"])
    for kind in dict.fromkeys(defense.model):
        print(f"\n== defense, {kind}")
        print(defense[defense.model == kind].drop(columns="model").round(3).to_string(index=False))


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--folder", default="tail_lean")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    out = wd.OUT / args.folder
    out.mkdir(parents=True, exist_ok=True)
    if not args.summary:
        with one_thread():
            run_seasons(range(args.first, args.last + 1), args.draws, out)
    summary(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
