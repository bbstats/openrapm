"""Read-only: experiment 148's side panels, checked before any build reads them (notes/DECISIONS.md, "Experiment 148").

The side panels (outputs/prior148/, built with config_prior148_panel.yaml) are the shipped panels with four more
columns filled: Box Adj's two matchup inputs on the defense end and each shuffled among the season's players.

  1. every older column of the side season panel and of the side season-so-far panel equals the shipped panels',
     seasons 1997-2026, row for row.  Two differences are expected and reported, not failed: the eight per-game
     matchup inputs of experiment 120 (features.MATCHUP_GAME_INPUTS), all missing in the shipped panels because those
     were built while the matchup files were lost (2026-11-16 until their refetch of 2026-12-08), which no shipped
     list and no arm reads; and the score state of a row with no possessions, which is filled with the panel's mean
     (panel.fill_missing_score_state), a mean the shipped season-so-far panel takes over 2027's rows too, on rows
     that weigh nothing in any fit
  2. the four new columns are missing in every season before 2018, and in the shipped panels where they exist
  3. each season of 2018-2026: the two inputs equal data/matchups.matchup_defence_inputs on Box Adj's own stint rows
     (commands.build.season_lineup_rows) and the season's offense rows with possessions, the numbers experiment 147's
     build read; a player's two rows hold the same values
  4. each season's shuffled copies are the season's values on other players: the same values, the same players
     missing, and how many players kept their own
  5. coverage, printed: players with a value and the share of defensive possessions they hold, by season, and by share
     in the season-so-far panel

    .venv/Scripts/python scratch/2026-12-08_wing_defense/panelcheck148.py
Exits 1 when a check fails.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from openrapm.commands.build import season_lineup_rows  # noqa: E402
from openrapm.data.config import load_config  # noqa: E402
from openrapm.data.matchups import matchup_defence_inputs  # noqa: E402
from openrapm.features import (  # noqa: E402
    CLOSENESS,
    MATCHUP_DEFENCE_GAME_INPUTS,
    MATCHUP_DEFENCE_PLACEBO,
    MATCHUP_GAME_INPUTS,
)

SIDE = ROOT / "outputs" / "prior148"
NEW = [*MATCHUP_DEFENCE_GAME_INPUTS, *MATCHUP_DEFENCE_PLACEBO]
FAILED = []


def check(ok: bool, text: str) -> None:
    print(("ok      " if ok else "FAILED  ") + text, flush=True)
    if not ok:
        FAILED.append(text)


def same_old_columns(side: pd.DataFrame, shipped: pd.DataFrame, keys: list, what: str) -> None:
    shipped = shipped[shipped.season <= 2026]
    old = [column for column in shipped.columns if column not in NEW]
    check(set(old) | set(NEW) == set(side.columns), f"{what}: the side panel's columns are the shipped ones and the four")
    a = side.sort_values(keys, kind="mergesort").reset_index(drop=True)
    b = shipped.sort_values(keys, kind="mergesort").reset_index(drop=True)
    check(len(a) == len(b) and (a[keys].to_numpy() == b[keys].to_numpy()).all(),
          f"{what}: the same {len(b):,} rows by {', '.join(keys)}")
    if len(a) != len(b):
        return
    differ = []
    played = a["possessions"].to_numpy(float) > 0
    lost = [column for column in MATCHUP_GAME_INPUTS if column in old and b[column].isna().all()]
    if lost:
        filled = float(a.loc[a.season >= 2018, lost[0]].notna().mean())
        print(f"note    {what}: the shipped panel's {len(lost)} per-game matchup inputs of experiment 120 are all "
              f"missing (built while the files were lost); the side panel has them for {filled:.1%} of the rows of "
              f"2018-2026.  No shipped list and no arm reads them")
    for column in old:
        if column in lost:
            continue
        left, right = a[column], b[column]
        if left.dtype.kind in "fiu" and right.dtype.kind in "fiu":
            left, right = left.to_numpy(float), right.to_numpy(float)
            equal = (left == right) | (np.isnan(left) & np.isnan(right))
            if column in CLOSENESS and not equal.all():
                print(f"note    {what}: {column} differs on {int((~equal).sum()):,} rows, "
                      f"{int((~equal & played).sum()):,} of them with possessions (a row without any is filled "
                      f"with the panel's mean)")
                equal = equal | ~played
        else:
            equal = (left.astype(str) == right.astype(str)).to_numpy()
        if not equal.all():
            gap = np.nanmax(np.abs(left[~equal] - right[~equal])) if left.dtype.kind == "f" else np.nan
            differ.append((column, int((~equal).sum()), gap))
    check(not differ, f"{what}: the {len(old) - len(lost)} older columns compared equal the shipped panel's, every row")
    for column, count, gap in differ[:12]:
        print(f"          {column}: {count:,} rows differ, largest gap {gap:.3g}")
    for name in NEW:
        if name in shipped.columns:
            check(bool(shipped[name].isna().all()), f"{what}: the shipped panel's {name} is all missing")


def main() -> int:
    cfg = load_config()                                   # config.yaml: Box Adj's own read of the two inputs
    side = pd.read_parquet(SIDE / "season_panel.parquet")
    shipped = pd.read_parquet(ROOT / "outputs" / "season_panel.parquet")
    print(f"side season panel: {len(side):,} rows, {side.shape[1]} columns, seasons {side.season.min()}-"
          f"{side.season.max()}; shipped: {len(shipped):,} rows, {shipped.shape[1]} columns", flush=True)
    same_old_columns(side, shipped, ["season", "side", "player_id"], "season panel")
    so_far_path = SIDE / "season_panel_so_far.parquet"
    so_far = pd.read_parquet(so_far_path) if so_far_path.exists() else None
    if so_far is None:
        check(False, "the side season-so-far panel is not on disk")
    else:
        same_old_columns(so_far, pd.read_parquet(ROOT / "outputs" / "season_panel_so_far.parquet"),
                         ["share", "season", "side", "player_id"], "season-so-far panel")
    check(bool(side.loc[side.season < 2018, NEW].isna().all().all()), "season panel: all four missing before 2018")
    if so_far is not None:
        check(bool(so_far.loc[so_far.season < 2018, NEW].isna().all().all()),
              "season-so-far panel: all four missing before 2018")
    rows = []
    for season in range(2018, 2027):
        part = side[side.season == season]
        offence, defence = part[part.side == "O"].set_index("player_id"), part[part.side == "D"].set_index("player_id")
        both = offence.index.intersection(defence.index)
        o, d = offence.loc[both, NEW].to_numpy(float), defence.loc[both, NEW].to_numpy(float)
        same_rows = bool(((o == d) | (np.isnan(o) & np.isnan(d))).all())
        want = matchup_defence_inputs(cfg, season, season_lineup_rows(cfg, season),
                                      part[(part.side == "O") & (part.possessions > 0)])
        want = want.dropna(how="all")
        players = part.drop_duplicates("player_id").set_index("player_id")
        got = players[MATCHUP_DEFENCE_GAME_INPUTS].dropna(how="all")
        # a defender of the league's matchup files who is not among the season's rated players has no row anywhere
        unrated = sorted(set(want.index) - set(players.index))
        if unrated:
            print(f"note    {season}: {len(unrated)} defenders of the matchup files are not in the season panel "
                  f"({unrated[:5]}); no rating exists for them")
        want = want[want.index.isin(players.index)]
        same_players = sorted(got.index) == sorted(want.index)
        gap = np.nan
        if same_players:
            left, right = got.loc[want.index].to_numpy(float), want.to_numpy(float)
            gap = float(np.nanmax(np.abs(left - right))) if (np.isnan(left) == np.isnan(right)).all() else np.inf
        copies = players[MATCHUP_DEFENCE_PLACEBO]
        has, has_copy = players[MATCHUP_DEFENCE_GAME_INPUTS].notna().any(axis=1), copies.notna().any(axis=1)
        real = players.loc[has, MATCHUP_DEFENCE_GAME_INPUTS].to_numpy(float)
        moved = copies[has].to_numpy(float)
        key = lambda values: sorted(map(tuple, np.nan_to_num(values, nan=-1e9)))   # noqa: E731
        permuted = bool((has == has_copy).all()) and key(real) == key(moved)
        kept = int((np.nan_to_num(real, nan=-1e9) == np.nan_to_num(moved, nan=-1e9)).all(axis=1).sum())
        on_defence = defence.loc[defence.index.isin(got.index), "possessions"].sum() / defence.possessions.sum()
        check(same_rows and same_players and gap < 1e-9 and permuted,
              f"{season}: the two inputs equal Box Adj's read (largest gap {gap:.1e}), a player's two rows agree, "
              f"the copies are the same values moved")
        rows.append({"season": season, "players": int(players.shape[0]), "with a value": int(has.sum()),
                     "share of defensive possessions": round(float(on_defence), 4), "kept their own value": kept,
                     "harder cover sd": round(float(got.iloc[:, 0].std()), 3),
                     "turnovers forced sd": round(float(got.iloc[:, 1].std()), 3)})
    pd.set_option("display.width", 200)
    print("\nthe season panel, 2018-2026:")
    print(pd.DataFrame(rows).to_string(index=False))
    if so_far is not None:
        late = so_far[(so_far.season >= 2018) & (so_far.side == "D")]
        cover = late.assign(has=late[MATCHUP_DEFENCE_GAME_INPUTS].notna().any(axis=1)).groupby("share").apply(
            lambda g: pd.Series({"rows": len(g), "with a value": int(g.has.sum()),
                                 "share of defensive possessions": round(g.possessions[g.has].sum()
                                                                         / g.possessions.sum(), 4)}))
        print("\nthe season-so-far panel, defense rows of 2018-2026 by share:")
        print(cover.to_string())
    print("\n" + ("every check passed" if not FAILED else f"{len(FAILED)} checks FAILED"))
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
