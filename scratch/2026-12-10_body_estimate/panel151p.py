"""Experiment 151's full build, `product151`: its side config and side panel, and the checks on them (the owner,
2026-12-11, through the question tool: "Adopt and publish both (Recommended)"; notes/DECISIONS.md, "Experiment 151:
adopted").

    panel151p.py config   writes config_product151.yaml: config.yaml as it stands, paths.panel moved to
                          outputs/product151/ and panel_body_estimate on; then checks that it reads as config.yaml
                          with those two changes and nothing else
    panel151p.py panel    the morning's season panel, outputs/season_panel.parquet, with the estimate's four columns
                          filled (data.panel.with_body_estimate), written to outputs/product151/ with the estimate's
                          lines beside it.  Nothing is fetched and no shared file is written.  Then the checks: every
                          other column is the morning panel's; the lines of 1997-2026 are the test build's
                          (outputs/est151/body_estimate.json); the four columns of 1997-2026 are the test build's
                          side panel's; 2026-27's four columns are filled
    panel151p.py k10      the tenth folds est151a_k10: every season of 1997-2026 has player files, and every player
                          file has the four columns filled

Exit 1 on any problem, so the driver stops.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.data.config import load_config
from openrapm.data.panel import with_body_estimate
from openrapm.data.seasons import trainable_through

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SIDE = HERE / "config_product151.yaml"
SIDE_PANEL = "outputs/product151/season_panel.parquet"
MAIN_PANEL = ROOT / "outputs" / "season_panel.parquet"
TEST_DIR = ROOT / "outputs" / "est151"
ESTIMATE = ["height_in_from_stats", "weight_lb_from_stats",
            "height_in_from_stats_shuffled", "weight_lb_from_stats_shuffled"]
KEYS = ["side", "player_id", "season"]
PANEL_LINE = "  panel: outputs/season_panel.parquet   # openrapm data panel: one row per player, season and side\n"
HEADER = """# Experiment 151's full build, product151 (the owner, 2026-12-11, through the question tool: "Adopt and publish both
# (Recommended)"): config.yaml as it stood when the build started, with the season panel read from
# outputs/product151/, the morning's panel with the estimate's four columns filled, and panel_body_estimate on, so a
# fold or a season so far fills them from the lines beside that panel.  Written by
# scratch/2026-12-10_body_estimate/panel151p.py config; nothing else differs from config.yaml.
"""


def config() -> int:
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    if text.count(PANEL_LINE) != 1:
        print(f"FAILED config.yaml's panel line is not found once: {text.count(PANEL_LINE)}")
        return 1
    if "panel_body_estimate" in text:
        print("FAILED config.yaml already names panel_body_estimate")
        return 1
    side = HEADER + "\n" + text.replace(PANEL_LINE, PANEL_LINE.replace("outputs/season_panel.parquet", SIDE_PANEL))
    side = side.rstrip("\n") + "\n\npanel_body_estimate: true   # experiment 151's estimate filled in the panel\n"
    SIDE.write_text(side, encoding="utf-8")
    shipped, mine = load_config(ROOT / "config.yaml"), load_config(SIDE)
    if mine.pop("panel_body_estimate", None) is not True:
        print("FAILED the side config does not read panel_body_estimate: true")
        return 1
    if mine["paths"].pop("panel") != SIDE_PANEL:
        print("FAILED the side config's panel path")
        return 1
    shipped["paths"].pop("panel")
    if mine != shipped:
        print("FAILED the side config differs from config.yaml in more than the two keys")
        return 1
    print(f"ok: {SIDE.name} is config.yaml with paths.panel {SIDE_PANEL} and panel_body_estimate: true")
    return 0


def gap_of(a: pd.Series, b: pd.Series) -> float:
    x, y = a.to_numpy(float), b.to_numpy(float)
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        return float("inf")
    both = ~np.isnan(x)
    return float(np.max(np.abs(x[both] - y[both]))) if both.any() else 0.0


def panel() -> int:
    cfg = load_config(SIDE)
    through = trainable_through(cfg)
    if through != 2026:
        print(f"FAILED the finished seasons run through {through}, not 2026")
        return 1
    morning = pd.read_parquet(MAIN_PANEL)
    print(f"the morning panel: {len(morning):,} rows, {morning.shape[1]} columns, seasons "
          f"{int(morning.season.min())}-{int(morning.season.max())}; the four columns empty "
          f"{all(morning[c].isna().all() for c in ESTIMATE)}")
    filled = with_body_estimate(cfg, morning.copy())
    target = ROOT / SIDE_PANEL
    target.parent.mkdir(parents=True, exist_ok=True)
    filled.to_parquet(target, index=False)
    side = pd.read_parquet(target)
    problems = []
    if list(side.columns) != list(morning.columns) or not side[KEYS].equals(morning[KEYS]):
        problems.append("the side panel's columns or rows are not the morning panel's")
    else:
        for column in [c for c in morning.columns if c not in ESTIMATE]:
            if pd.api.types.is_numeric_dtype(morning[column]):
                if gap_of(side[column], morning[column]) > 0:
                    problems.append(f"{column} differs from the morning panel")
            elif not side[column].astype(str).equals(morning[column].astype(str)):
                problems.append(f"{column} differs from the morning panel")
    mine = json.loads((target.parent / "body_estimate.json").read_text(encoding="utf-8"))
    test = json.loads((TEST_DIR / "body_estimate.json").read_text(encoding="utf-8"))
    for key in ("counts", "listings", "groups", "penalty", "exclude_near", "trained_through"):
        if mine[key] != test[key]:
            problems.append(f"the lines' {key} is not the test build's: {mine[key]} against {test[key]}")
    worst = max(float(np.max(np.abs(np.asarray(mine["lines"][s]) - np.asarray(test["lines"][s]))))
                for s in map(str, range(1997, 2027)))
    print(f"the lines of 1997-2026 against the test build's: largest gap {worst:.1e}; seasons here "
          f"{min(map(int, mine['lines']))}-{max(map(int, mine['lines']))}")
    if worst > 1e-9 or "2027" not in mine["lines"]:          # two fits of the same rows differ in the last digits
        problems.append("the lines of 1997-2026 are not the test build's, or 2027 has none")
    old = pd.read_parquet(TEST_DIR / "season_panel.parquet", columns=KEYS + ESTIMATE)
    both = side[side.season.between(1997, 2026)][KEYS + ESTIMATE].merge(old, on=KEYS, how="outer",
                                                                        suffixes=("", "_test"), indicator=True)
    if (both._merge != "both").any():
        problems.append(f"{int((both._merge != 'both').sum())} rows of 1997-2026 are in one panel alone")
    gaps = {c: gap_of(both[c], both[c + "_test"]) for c in ESTIMATE}
    print("the four columns of 1997-2026 against the test build's side panel, largest gap: "
          + ", ".join(f"{c} {g:.1e}" for c, g in gaps.items()))
    if max(gaps.values()) > 1e-9:
        problems.append("the four columns of 1997-2026 are not the test build's")
    now = side[side.season == 2027]
    empty = {c: int(now[c].isna().sum()) for c in ESTIMATE}
    played = now[now.possessions > 0]
    print(f"2026-27: {len(now):,} rows, {len(played):,} with possessions; missing values {empty}; height estimate "
          f"of the rows with possessions from {played.height_in_from_stats.min():.2f} to "
          f"{played.height_in_from_stats.max():.2f} inches about the season's mean")
    if any(played[c].isna().any() for c in ESTIMATE):
        problems.append("2026-27 has a row with possessions whose estimate is missing")
    for line in problems:
        print("FAILED", line)
    if not problems:
        print(f"ok: {SIDE_PANEL} is the morning panel with the estimate, the test build's for 1997-2026")
    return 1 if problems else 0


def k10() -> int:
    folder = ROOT / "outputs" / "within" / "est151a_k10"
    files = sorted(folder.glob("players_*.parquet"))
    seasons = sorted({int(path.stem.split("_")[1]) for path in files})
    problems = [f"no player files for {s}" for s in range(1997, 2027) if s not in seasons]
    for path in files:
        table = pd.read_parquet(path)
        missing = [c for c in ESTIMATE if c not in table.columns or table[c].isna().any()]
        if missing:
            problems.append(f"{path.name}: {missing} missing or not filled")
    print(f"est151a_k10: {len(files)} player files over {len(seasons)} seasons, {len(problems)} problems")
    for line in problems[:25]:
        print("FAILED", line)
    return 1 if problems or not files else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit({"config": config, "panel": panel, "k10": k10}[sys.argv[1]]())
