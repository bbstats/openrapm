"""One regular season, 2013-14 to 2026-27, from the served counts on disk: one command, one table, one summary row.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/check_season.py <season> [--partial]
        [--no-defender] [--cache DIR] [--out DIR]

season 2014 = 2013-14 ... 2027 = 2026-27.  Runs, in order:
    the range solve per quarter, truth-free (season_run.py: counts, ranges), with both placebos
    the closest-defender solve per quarter, where the season serves the closest defender (DEFENDER_COUNTS)
    the make-model test held out by game (make), and the checks and the per-shot file (checks)
    the score against the per-shot log, where there is one (score)
    the dribble and touch-time solve per game with its placebos (fields.py)
then prints one table and appends one row to <out>/seasons_summary.csv.

It refuses a season whose range counts (and defender counts, where used) or dribble and touch counts are not on disk
for every game date, unless --partial.  --no-defender ignores the defender counts (every file name gets "_nodef").
--cache and --out put every cached and written file in other folders (a rerun from nothing, for a regression check).
Reads only: data/tracking/pinning_counts/<season>/, data/tracking/fields_counts/<season>/, shared/, data/raw/.
If a season has no floor table in shared/ (or the season in progress has one older than its dates), it runs
shared/floor_log.py, the one script allowed to write there.

The rules that differ by season are at the top of season_run.py: DEFENDER_COUNTS, TRUTH_LOG, DEFENDER_PRIOR_LOGS,
IN_PROGRESS.
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED = HERE.parent / "shared"


def season_dates(season, in_progress):
    """The season's game dates as the pull plans them (season_pull/pull_seasons.py season_dates)."""
    import pandas as pd
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    g = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    d = pd.to_datetime(g.GAME_DATE).dt.strftime("%Y-%m-%d")
    if season == in_progress:
        d = d[d <= (datetime.date.today() - datetime.timedelta(days=2)).strftime("%Y-%m-%d")]
    return sorted(d.unique())


def ensure_floor(season, dates):
    import pandas as pd
    path = SHARED / f"floor_{season}_RS.parquet"
    stale = False
    if path.exists():
        from openrapm.data.config import load_config
        from openrapm.data.ingest import load_gamelog
        f = pd.read_parquet(path, columns=["game_id"])
        g = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
        g["d"] = pd.to_datetime(g.GAME_DATE).dt.strftime("%Y-%m-%d")
        want = set(g.GAME_ID[g.d.isin(dates)].astype(str).str.zfill(10))
        stale = not want <= set(f.game_id)
    if not path.exists() or stale:
        print(f"floor table for {season} {'out of date' if stale else 'missing'}: running shared/floor_log.py",
              flush=True)
        subprocess.run([sys.executable, str(SHARED / "floor_log.py"), str(season), "RS"], check=True, cwd=str(ROOT))


def pick(df, col, val, out="gain"):
    r = df[df[col] == val]
    return float(r[out].iloc[0]) if len(r) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("season", type=int)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--no-defender", action="store_true")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cache:
        os.environ["SEASON_CACHE"] = str(Path(a.cache).resolve())
    if a.out:
        os.environ["SEASON_OUT"] = str(Path(a.out).resolve())
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    sys.path.insert(0, str(HERE))
    sys.stdout.reconfigure(encoding="utf-8")
    import pandas as pd
    pd.set_option("display.width", 250)
    import season_run as sr
    import fields
    from base import OUT, date_complete

    season = a.season
    T0 = time.time()
    if a.no_defender:
        sr.CONF.update(use_defender=False, suffix="_nodef")
    dfd = sr.has_defender(season)
    dates = season_dates(season, sr.IN_PROGRESS)
    ensure_floor(season, dates)
    import numpy as np
    floor = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet", columns=["game_id", "period"])
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    g = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    g["d"] = pd.to_datetime(g.GAME_DATE).dt.strftime("%Y-%m-%d")
    ot_dates = set(g.d[g.GAME_ID.astype(str).str.zfill(10).isin(set(floor.game_id[floor.period > 4]))])
    rc = [d for d in dates if date_complete(season, d, d in ot_dates, defender=dfd)]
    fc = [d for d in dates if fields.complete(season, d)]
    print(f"{season}: {len(dates)} game dates; range{' and defender' if dfd else ''} counts complete on {len(rc)}, "
          f"dribble and touch counts on {len(fc)}; defender counts {'used' if dfd else 'not used'}; truth log "
          f"{'yes' if season in sr.TRUTH_LOG else 'no'}; defender prior trained on "
          f"{list(sr.prior_logs(season)) if dfd else 'n/a'}", flush=True)
    if (len(rc) < len(dates) or len(fc) < len(dates)) and not a.partial:
        raise SystemExit(f"not complete: {len(dates) - len(rc)} dates lack range counts, {len(dates) - len(fc)} lack "
                         f"dribble and touch counts.  Rerun with --partial to use what is on disk.")
    if not rc:
        raise SystemExit("no complete dates at all")
    for st in sr.STEPS:
        t0 = time.time()
        sr.say(f"--- {st} ---")
        getattr(sr, f"step_{st}")(season)
        sr.say(f"--- {st} done in {time.time() - t0:.0f}s ---")
    ftag = fields.run(season)

    # ------------------------------------------------ the summary
    day, sv, de, sdates, _ = sr.season_set(season)
    tag = sr.tag_of(season, sdates)
    ck = pd.read_csv(OUT / f"{tag}_checks.csv")
    mk = pd.read_csv(OUT / f"{tag}_make_all.csv")
    by = pd.read_csv(OUT / f"{tag}_make_by_spot.csv")
    REAL = "+ recovered range chances, truth-free prior"
    row = dict(season=season, variant="no defender counts" if a.no_defender else "", run_at=time.strftime(
        "%Y-%m-%d %I:%M %p"), dates_complete=len(sdates), dates_in_season=len(dates), attempts=len(day),
        shooter_quarters_ranges_add_up=pick(ck, "check", "shooter-quarter-values whose four ranges equal his attempts",
                                            "value"),
        attempts_no_range=pick(ck, "check", "share of attempts with no range (attempts less the four ranges, at "
                                            "least 0)", "value"),
        attempts_forced=pick(ck, "check", "share of attempts whose range is forced outright", "value"),
        range_gain=pick(mk, "inputs", REAL), range_gain_se=pick(mk, "inputs", REAL, "gain_se_by_game"))
    for v in ("twos", "threes"):
        b = by[(by.spot == v) & (by.inputs == REAL)]
        row[f"range_gain_{v}"] = float(b.gain.iloc[0])
        row[f"range_gain_{v}_se"] = float(b.gain_se_by_game.iloc[0])
    for nm, lab in [("placebo_moved_quarter", "PLACEBO + truth-free, counts moved to another quarter"),
                    ("placebo_same_attempts", "PLACEBO + truth-free, counts from another date's shooter with the same "
                                              "attempts")]:
        row[nm] = pick(mk, "inputs", lab)
        row[nm + "_se"] = pick(mk, "inputs", lab, "gain_se_by_game")
    if ftag:
        fm = pd.read_csv(OUT / f"{ftag}_fields_make.csv")
        fm = fm[fm.subset == "all"]
        for nm, lab in [("dribble_touch_gain", "+ dribble and touch chances"),
                        ("dribble_touch_beyond_own_next_game", "= this game's dribble and touch counts beyond his own "
                                                               "next game's"),
                        ("dribble_touch_placebo_same_attempts", "PLACEBO both, another date's shooter-game with the "
                                                                "same attempts")]:
            row[nm] = pick(fm, "inputs", lab)
            row[nm + "_se"] = pick(fm, "inputs", lab, "gain_se_by_game")
        row["fields_dates"] = int(ftag.rsplit("_f", 1)[1])
    if season in sr.TRUTH_LOG:
        rs = pd.read_csv(OUT / f"{tag}_range_scores.csv")
        r = rs[(rs.method == "truth-free, placed per quarter") & (rs.subset == "all")]
        row["range_right"] = float(r.top1.iloc[0])
        row["range_right_se"] = float(r.top1_se.iloc[0])
        if dfd:
            ds = pd.read_csv(OUT / f"{tag}_defender_scores.csv")
            r = ds[(ds.method == "fitted per quarter") & (ds.subset == "all")]
            row["defender_right"] = float(r.top1.iloc[0])
            row["defender_right_se"] = float(r.top1_se.iloc[0])
    if dfd:
        bf = pd.read_csv(OUT / f"{tag}_blocker_fouler.csv")
        f = bf[bf.method == "fitted to the counts"]
        row["most_likely_is_blocker"] = float(f[f.check.str.startswith("blocked")].most_likely_is_him.iloc[0])
        row["most_likely_is_fouler"] = float(f[f.check.str.startswith("made")].most_likely_is_him.iloc[0])
    summ = OUT / "seasons_summary.csv"
    old = pd.read_csv(summ) if summ.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(summ, index=False)
    show = pd.Series(row)
    print("\n" + show.to_frame("value").to_string())
    print(f"\nper-shot file: {OUT / f'{tag}_per_shot.parquet'}; summary row appended to {summ}; "
          f"{(time.time() - T0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
