"""Experiment 151's side panels against what they must equal, before anything is rated on them.

1. The season panel: every column the shipped panel holds equals it, season by season, 1997-2026.
2. The estimate's lines, outputs/est151/body_estimate.json, equal the screen's (experiment 150, reading 8,
   outputs/direct/oncourt150_screen/names.json), the same 38 counts in the same order.
3. The four new columns: filled on every row of every season, each estimate the same on a player's two rows, and the
   shuffled copies the same pairs moved among the season's players.
4. The season so far: every column the shipped one holds equals it.  Today's code builds three of its playing-time
   columns and the matchup columns otherwise than the shipped file of 2026-11-17, which every build since has read,
   so the side file is the shipped one with the four new columns of the rebuilt one joined on
   (outputs/est151/season_panel_so_far_rebuilt.parquet; the 38 counts are the same in both).

    .venv/Scripts/python scratch/2026-12-10_body_estimate/panelcheck151.py [--so-far-only]
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import features as feat

SIDE = "outputs/est151"
NEW = [*feat.BODY_ESTIMATE, *feat.BODY_ESTIMATE_PLACEBO]


def same_columns(side: pd.DataFrame, shipped: pd.DataFrame, keys: list, label: str) -> list:
    """The columns of `shipped` whose values differ from `side`'s on the same rows, printed with their largest gap."""
    shipped = shipped[shipped.season.astype(int) <= 2026]
    side = side[side.season.astype(int) <= 2026]
    left = side.set_index(keys).sort_index()
    right = shipped.set_index(keys).sort_index()
    if not left.index.equals(right.index):
        print(f"{label}: the rows differ, {len(left)} side against {len(right)} shipped")
        return ["rows"]
    bad = []
    for column in right.columns:
        if column not in left.columns:
            print(f"{label}: {column} missing from the side panel")
            bad.append(column)
            continue
        a, b = left[column], right[column]
        if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
            a, b = a.to_numpy(float), b.to_numpy(float)
            both = np.isnan(a) & np.isnan(b)
            gap = np.where(both, 0.0, np.abs(a - b))
            if np.isnan(gap).any() or gap.max() > 1e-9:
                print(f"{label}: {column} differs, largest gap {np.nanmax(gap):.3g}, "
                      f"{int((np.isnan(gap) | (gap > 1e-9)).sum())} rows")
                bad.append(column)
        elif not a.equals(b):
            print(f"{label}: {column} differs")
            bad.append(column)
    print(f"{label}: {len(right.columns)} shipped columns compared on {len(right)} rows, {len(bad)} differ")
    return bad


def main() -> int:
    so_far_only = "--so-far-only" in sys.argv
    failed = False
    if not so_far_only:
        side = pd.read_parquet(f"{SIDE}/season_panel.parquet")
        shipped = pd.read_parquet("outputs/season_panel.parquet")
        print(f"side panel: {len(side)} rows, {side.season.nunique()} seasons, {side.shape[1]} columns")
        failed |= bool(same_columns(side, shipped, ["season", "side", "player_id"], "season panel"))

        stored = json.load(open(f"{SIDE}/body_estimate.json", encoding="utf-8"))
        screen = json.load(open("outputs/direct/oncourt150_screen/names.json", encoding="utf-8"))
        if stored["counts"] != feat.BODY_ESTIMATE_COUNTS or screen["pbp"] != feat.BODY_ESTIMATE_COUNTS:
            print("the counts' order is not the screen's")
            failed = True
        gaps = []
        for season, value in screen["estimate_coefficients"].items():
            ours, theirs = np.asarray(stored["lines"][season]), np.asarray(value)
            gaps.append(float(np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs))))
        print(f"the lines against the screen's: {len(gaps)} seasons, largest relative gap {max(gaps):.2g}; "
              f"trained through {stored['trained_through']}, groups {stored['groups']}, "
              f"penalty {stored['penalty']}, seasons left out each side {stored['exclude_near']}")
        failed |= max(gaps) > 1e-8

        for season, rows in side.groupby("season"):
            values = rows[NEW]
            if values.isna().any().any():
                print(f"{season}: {int(values.isna().any(axis=1).sum())} rows without the estimate")
                failed = True
            by_side = {s: rows[rows.side == s].set_index("player_id")[NEW].sort_index() for s in ("O", "D")}
            if not by_side["O"].equals(by_side["D"].reindex(by_side["O"].index)):
                print(f"{season}: a player's two rows differ")
                failed = True
            real = by_side["O"][feat.BODY_ESTIMATE].to_numpy().round(9)
            copies = by_side["O"][feat.BODY_ESTIMATE_PLACEBO].to_numpy().round(9)
            if sorted(map(tuple, real)) != sorted(map(tuple, copies)) or np.allclose(real, copies):
                print(f"{season}: the copies are not the estimates moved among the players")
                failed = True
        offence = side[side.side == "O"]
        listed = offence[list(feat.LISTED_BODY)]
        centred = listed - listed.groupby(offence.season).transform("mean")
        for name, listing in zip(feat.BODY_ESTIMATE, feat.LISTED_BODY):
            ok = centred[listing].notna()
            r = np.corrcoef(offence.loc[ok, name], centred.loc[ok, listing])[0, 1]
            print(f"{name} against the season-centered listing, every season: correlation {r:.3f}")

    so_far = pd.read_parquet(f"{SIDE}/season_panel_so_far.parquet")
    shipped_so_far = pd.read_parquet("outputs/season_panel_so_far.parquet")
    keys = [k for k in ("season", "share", "side", "player_id") if k in shipped_so_far.columns]
    print(f"side season so far: {len(so_far)} rows; keys {keys}")
    bad = same_columns(so_far, shipped_so_far, keys, "season so far")
    finished = so_far[so_far.season.astype(int) <= 2026]     # 2026-27's rows are never trained on, and have no line
    if finished[NEW].isna().any().any():
        print(f"season so far: {int(finished[NEW].isna().any(axis=1).sum())} rows without the estimate")
        failed = True
    if bad:
        print("season so far: differs from the shipped file of 2026-11-17 in the columns above; the preflight decides")
    print("FAILED" if failed else "the side panels hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
