"""Experiment 149's full build (notes/DECISIONS.md, "Experiment 149", The full build): what the build under the side
name `product149` rests on, checked before and after its tenth folds.  Step 4 reads its multipliers to a full season
with folds that hold back a tenth of a season's games (`--extrapolate-folds`).  The repaired build's saved boosters
cover 2018-2026, so its tenth folds of 1997-2017 are today's files: a season before 2018 has no matchup box scores, its
line is solved without the two inputs, and its fold files are today's.

    stitch149k10.py config    the side config against config.yaml: the same values but for the one key, paths in full
    stitch149k10.py check     every tenth fold of a season before 2018 that the stopped run wing147b_k10 finished,
                              against today's rd143_k10: the players files and the held-back games' files
    stitch149k10.py copy      rd143_k10's files of 1997-2017 copied to outputs/within/wing149_k10, where the build's
                              own tenth folds of 2018-2026 are written next; boosters.json, summary.parquet and
                              checks.parquet are the folds command's own and are not copied
    stitch149k10.py padded    after those folds: Box Adj's part on defense of the fold players under 100 defensive
                              possessions, wing149_k10 less today's rd143_k10, 2018-2026.  As counted 28% of them
                              stood 0.5 or more from today's in the test build's folds; padded 0.2% did

Each exits 1 when its check fails.  Nothing of today's build is changed.
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from samefolds147b import held_back_gap, players_gap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WITHIN = ROOT / "outputs" / "within"
SIDE = Path(__file__).resolve().parent / "config_wing149.yaml"
KEY = "matchup_defence_few_possessions"
TODAY, STOPPED, MINE = "rd143_k10", "wing147b_k10", "wing149_k10"
FIRST_OWN = 2018
FILES_A_SEASON = 30 * 3 + 3          # 30 folds x (fold, players, test) + folds, players_all, reproduce
SAME = 1e-9
SMALL, BIG_MOVE, MOST = 100, 0.5, 0.02
SEASON_OF = re.compile(r"^(?:fold|players|test|folds|reproduce)_(\d{4})[_.]")


def config() -> int:
    shipped = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    side = yaml.safe_load(SIDE.read_text(encoding="utf-8"))
    problems = []
    if side.get(KEY) != "padded":
        problems.append(f"the side config's {KEY} is {side.get(KEY)!r}")
    if KEY in shipped:
        problems.append(f"config.yaml sets {KEY} to {shipped[KEY]!r}; the published build is no longer as counted")
    for key in sorted((set(shipped) | set(side)) - {KEY, "paths"}):
        if shipped.get(key) != side.get(key):
            problems.append(f"{key}: config.yaml {shipped.get(key)!r}, the side config {side.get(key)!r}")
    for name in sorted(set(shipped["paths"]) | set(side["paths"])):
        here, there = shipped["paths"].get(name), side["paths"].get(name)
        if here is None or there is None or (ROOT / here).resolve() != Path(there).resolve():
            problems.append(f"paths.{name}: config.yaml {here!r}, the side config {there!r}")
    for problem in problems:
        print(f"FAILED {problem}")
    if not problems:
        print(f"ok: the side config is config.yaml with {KEY}: padded; {len(shipped) - 1} other keys and "
              f"{len(shipped['paths'])} paths the same")
    return 1 if problems else 0


def check() -> int:
    rows, unread = [], 0
    for season in range(1997, FIRST_OWN):
        gaps, held = [], []
        for record in sorted((WITHIN / STOPPED).glob(f"fold_{season}_r*_f*.json")):
            stem = record.stem[len("fold_"):]
            mine = [WITHIN / STOPPED / f"players_{stem}.parquet", WITHIN / STOPPED / f"test_{stem}.npz"]
            twin = [WITHIN / TODAY / path.name for path in mine]
            if not all(path.exists() for path in mine + twin):
                unread += 1
                continue
            try:
                gaps.append(players_gap(mine[0], twin[0]))
                held.append(held_back_gap(mine[1], twin[1]))
            except Exception as problem:   # a file the stopped run was writing when it was stopped
                unread += 1
                print(f"note: {stem} could not be read ({type(problem).__name__}), left out")
        if gaps:
            rows.append({"season": season, "folds": len(gaps), "players": max(gaps), "held_back": max(held)})
    table = pd.DataFrame(rows)
    if not len(table):
        print(f"FAILED no fold of {STOPPED} before {FIRST_OWN} could be compared")
        return 1
    print(table.to_string(index=False, float_format="%.1e"))
    worst = float(max(table.players.max(), table.held_back.max()))
    ok = worst < SAME and int(table.folds.sum()) >= 300
    print(f"{'ok' if ok else 'FAILED'}: {int(table.folds.sum())} tenth folds of {int(table.season.min())}-"
          f"{int(table.season.max())} built with the two inputs in Box Adj's list against today's, largest difference "
          f"{worst:.1e}; {unread} unfinished folds left out")
    return 0 if ok else 1


def copy() -> int:
    target = WITHIN / MINE
    if target.exists() and any(target.iterdir()):
        print(f"FAILED {target} already holds files; remove it or pick another name")
        return 1
    target.mkdir(parents=True, exist_ok=True)
    counts = {}
    for path in sorted((WITHIN / TODAY).iterdir()):
        found = SEASON_OF.match(path.name)
        if found is None or not path.is_file():
            continue
        season = int(found.group(1))
        if season < FIRST_OWN:
            shutil.copy2(path, target / path.name)
            counts[season] = counts.get(season, 0) + 1
    short = {season: n for season, n in counts.items() if n != FILES_A_SEASON}
    ok = sorted(counts) == list(range(1997, FIRST_OWN)) and not short
    print(f"{'ok' if ok else 'FAILED'}: copied {sum(counts.values()):,} files of {min(counts)}-{max(counts)} from "
          f"{TODAY} to {MINE}, {FILES_A_SEASON} a season" + (f"; seasons short of that: {short}" if short else ""))
    return 0 if ok else 1


def padded() -> int:
    columns = ["side", "player_id", "poss_def", "second_prior_raw_def"]
    rows = []
    for season in range(FIRST_OWN, 2027):
        paths = sorted((WITHIN / MINE).glob(f"players_{season}_r*_f*.parquet"))
        if len(paths) != 30:
            print(f"FAILED {season}: {len(paths)} tenth folds in {MINE}, not 30")
            return 1
        for path in paths:
            mine = pd.read_parquet(path, columns=columns)
            today = pd.read_parquet(WITHIN / TODAY / path.name, columns=columns)
            mine = mine[mine.side == "D"].set_index("player_id")
            today = today[today.side == "D"].set_index("player_id").reindex(mine.index)
            small = mine.poss_def < SMALL
            gap = (mine.second_prior_raw_def - today.second_prior_raw_def)[small].abs()
            rows.append({"season": season, "players": int(small.sum()), "moved": int((gap >= BIG_MOVE).sum()),
                         "largest": float(gap.max()), "regulars_largest": float(
                             (mine.second_prior_raw_def - today.second_prior_raw_def)[mine.poss_def >= 1000].abs().max())})
    table = pd.DataFrame(rows).groupby("season").agg(folds=("players", "size"), players=("players", "sum"),
                                                     moved=("moved", "sum"), largest=("largest", "max"),
                                                     regulars_largest=("regulars_largest", "max"))
    print(table.round(3).to_string())
    share = table.moved.sum() / table.players.sum()
    reads = float(table.regulars_largest.min()) > 0.05      # a fold that read today's list would give today's numbers
    ok = share < MOST and reads
    print(f"{'ok' if ok else 'FAILED'}: {int(table.moved.sum())} of {int(table.players.sum()):,} fold players under "
          f"{SMALL} defensive possessions stand {BIG_MOVE} or more from today's on Box Adj's part on defense, "
          f"{share:.2%}; the test build's folds gave 0.17% padded and 28% as counted.  Every season's folds move a "
          f"regular by {table.regulars_largest.min():.2f} or more, so each read the two inputs")
    return 0 if ok else 1


def so_far() -> int:
    """The early-column sums written under the side config, wing149_so_far, against experiment 147's, wing147_so_far,
    which read the two inputs as counted: a season before 2018 has neither input, so its sums must be the same; a
    season from 2018 on must differ, or the padded inputs were not read."""
    import numpy as np
    mine, counted = ROOT / "outputs" / "early_columns" / "wing149_so_far", ROOT / "outputs" / "early_columns" / "wing147_so_far"
    paths = sorted(mine.glob("sums_*.npz"))
    same_before, differ_after, problems = 0, 0, []
    for path in paths:
        season = int(path.stem[-4:])
        with np.load(path) as a, np.load(counted / path.name) as b:
            if sorted(a.files) != sorted(b.files) or any(a[key].shape != b[key].shape for key in a.files):
                problems.append(f"{path.name}: other arrays than experiment 147's")
                continue
            same = all(np.allclose(a[key], b[key], rtol=1e-9, atol=1e-9) for key in a.files)
        if season < FIRST_OWN:
            same_before += int(same)
            if not same:
                problems.append(f"{path.name}: a season before {FIRST_OWN} differs from experiment 147's sums")
        else:
            differ_after += int(not same)
            if same:
                problems.append(f"{path.name}: the same as experiment 147's sums, so the padded inputs were not read")
    if len(paths) != 90:
        problems.append(f"{len(paths)} files of sums, not 90")
    for name in ("within.csv", "run.json"):
        if not (mine / name).exists():
            problems.append(f"{name} is missing")
    for problem in problems[:8]:
        print(f"FAILED {problem}")
    if not problems:
        print(f"ok: {len(paths)} files of early-column sums; the {same_before} of 1997-{FIRST_OWN - 1} are experiment "
              f"147's, the {differ_after} of {FIRST_OWN}-2026 differ from them, as padded inputs must")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit({"config": config, "check": check, "copy": copy, "padded": padded,
                      "so_far": so_far}[sys.argv[1]]())
