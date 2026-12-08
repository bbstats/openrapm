"""The wing-defense study's held-back stints: every held-back stint of the incumbent's within-season test with both
fives, saved once per season, as scratch/2026-11-23_synergy/extract.py saves them, with four things more: the game
and the stint's place in it (quarter, clock, score margin), so playoff and late-game stints can be read apart, and the
ten players' ratings split into the prior's part and the games' part after the shipped shrink, so a lean can be read
on the prior alone.

Read-only; no rating moves.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/05_extract.py --first=2018 --last=2026

Writes outputs/wing_defense/stints/stints_<season>.parquet; a season on disk is skipped, so a stopped run resumes.
Columns: repeat, fold, game_id, stint (its row in the season's stint files, regular season then playoffs), period,
frac_rem (share of the game left at its start), start_clock (seconds left in the period), margin_h (home margin at
its start), is_home_off, playoffs, team_off, team_def, y (points per 100), w (possessions), o1-o5, d1-d5,
rating_sum_off and rating_sum_def (the shipped ratings; defense as points allowed), prior_sum_off and prior_sum_def
(their prior parts), step3_sum_off and step3_sum_def (before the shrink), playing_time, playing_time_def, stand_ins,
is_gt, margin, margin_frem.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.commands.console import one_thread, use_utf8

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / "scripts" / "checks"
STINT_COLUMNS = ["game_id", "period", "frac_rem", "start_clock", "margin_h"]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def season_stints(cfg: dict, season: int) -> pd.DataFrame:
    """The season's stint files stacked, regular season then playoffs, the order the design numbers its stints in."""
    from openrapm.data.config import resolve
    from openrapm.data.ingest import played_phases
    folder = resolve(cfg, "stints")
    frames = [pd.read_parquet(folder / f"{season}_{phase}.parquet", columns=STINT_COLUMNS)
              for phase in played_phases(season, cfg)]
    out = pd.concat(frames, ignore_index=True)
    return out.assign(game_id=out.game_id.astype(str), stint=np.arange(len(out)))


def fold_stints(m154, wowy, audit, fold, teams: dict, design, step4: tuple, clock: pd.DataFrame) -> pd.DataFrame:
    rows = m154.held_back_rows(teams, design)
    index = rows["index"].to_numpy()
    lineup_o, lineup_d = m154.lineup_ids(design, index)
    stages = wowy.stage_ratings(audit, fold, step4)
    parts = audit.RatingParts.of(fold)
    shrunk = wowy.step4_parts(audit, fold, parts, step4)
    ids_o, ids_d = fold.rows["O"].player_id.to_numpy(), fold.rows["D"].player_id.to_numpy()
    prior_off = dict(zip(ids_o, shrunk["O"][0]))
    prior_allowed = dict(zip(ids_d, -np.asarray(shrunk["D"][0])))
    rating_off, allowed = stages["step4"]
    off, missing_o = m154.mapped(lineup_o, rating_off, fold.fill_o)
    dfn, missing_d = m154.mapped(lineup_d, allowed, fold.fill_d)
    step3_off, step3_allowed = stages["step3"]
    share_o = dict(zip(ids_o, fold.rows["O"].team_possession_share))
    share_d = dict(zip(ids_d, fold.rows["D"].team_possession_share))
    at = clock.set_index("stint").reindex(rows["stint"].to_numpy())
    if not (at.game_id.to_numpy() == rows.game_id.to_numpy()).all():
        raise SystemExit(f"{fold.stem}: the design's stint numbers do not match the stint files")
    frame = pd.DataFrame({
        "repeat": np.int8(fold.repeat), "fold": np.int8(fold.fold), "game_id": rows.game_id.to_numpy(),
        "stint": rows["stint"].to_numpy(np.int32), "period": at.period.to_numpy(np.int8),
        "frac_rem": at.frac_rem.to_numpy(np.float32), "start_clock": at.start_clock.to_numpy(np.float32),
        "margin_h": at.margin_h.to_numpy(np.float32),
        "team_off": rows.team_off.to_numpy(), "team_def": rows.team_def.to_numpy(),
        "is_home_off": rows.is_home_off.to_numpy(np.float32), "playoffs": (rows.phase == "PO").to_numpy(np.float32),
        "y": design.y[index], "w": design.w[index],
        "rating_sum_off": off.sum(axis=1), "rating_sum_def": dfn.sum(axis=1),
        "prior_sum_off": m154.mapped(lineup_o, prior_off, fold.fill_o)[0].sum(axis=1),
        "prior_sum_def": m154.mapped(lineup_d, prior_allowed, fold.fill_d)[0].sum(axis=1),
        "step3_sum_off": m154.mapped(lineup_o, step3_off, fold.fill_o)[0].sum(axis=1),
        "step3_sum_def": m154.mapped(lineup_d, step3_allowed, fold.fill_d)[0].sum(axis=1),
        "talent_spread_off": off.std(axis=1), "talent_spread_def": dfn.std(axis=1),
        "playing_time": m154.mapped(lineup_o, share_o, 0.0)[0].sum(axis=1),
        "playing_time_def": m154.mapped(lineup_d, share_d, 0.0)[0].sum(axis=1),
        "stand_ins": (missing_o.sum(axis=1) + missing_d.sum(axis=1)).astype(float),
        **m154.context_columns(design, index)})
    for k in range(5):
        frame[f"o{k + 1}"] = lineup_o[:, k].astype(np.int64)
        frame[f"d{k + 1}"] = lineup_d[:, k].astype(np.int64)
    frame = frame[frame.w > 0].reset_index(drop=True)
    for column in frame.columns:
        if frame[column].dtype == np.float64:
            frame[column] = frame[column].astype(np.float32)
    return frame


def main(argv=None) -> int:
    use_utf8()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folds", default="rd143")
    parser.add_argument("--out", default="outputs/wing_defense/stints")
    parser.add_argument("--first", type=int, default=1997)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    m154 = _load("selfcreation_check", CHECKS / "154_self_creation.py")
    wowy = m154._load("wowy_check", "151_wowy.py")
    from openrapm.data.config import load_config, resolve
    from openrapm.data.designs import DesignCache
    cfg = load_config()
    outputs = resolve(cfg, "outputs")
    within = resolve(cfg, "within") if "within" in cfg.get("paths", {}) else outputs / "within"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = argparse.Namespace(folds=args.folds, first=args.first, last=args.last, step4_from="", trade=0, null=0,
                              save_rows="")
    started = time.time()
    with one_thread():
        inputs = m154.run_inputs(spec, cfg, within, wowy)
        cache = DesignCache(cfg, keep=1)
        for season in sorted({fold.season for fold in inputs.folds}):
            if not args.first <= season <= args.last:
                continue
            target = out / f"stints_{season}.parquet"
            if target.exists():
                print(f"  {season}: on disk", flush=True)
                continue
            design = cache.season(season, "pts")
            clock = season_stints(cfg, season)
            stints = []
            for fold in (f for f in inputs.folds if f.season == season):
                teams = wowy.team_arrays(inputs.where[fold.stem], fold.stem)
                step4 = m154.step4_of(fold, inputs.multipliers, inputs.layer)
                stints.append(fold_stints(m154, wowy, inputs.audit, fold, teams, design, step4, clock))
            pd.concat(stints, ignore_index=True).to_parquet(target, index=False)
            print(f"  {season}: {sum(len(s) for s in stints):,} stints ({time.time() - started:.0f}s)", flush=True)
    print(f"done in {time.time() - started:.0f}s: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
