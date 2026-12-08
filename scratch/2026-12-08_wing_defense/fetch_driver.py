"""The per-game matchup files of 2018-2026, fetched again into a side folder (data/matchups_refetch), newest season
first, regular season and playoffs.  They were lost with the data on 2026-11-16 and never refetched.

The side folder, not data/raw: a finished season's folder with a game missing stops `matchup_pairs`, so a half-fetched
season under data/raw would stop any panel or fold build that reads it, the morning job's among them.

Each season is fetched by fresh processes of `openrapm data matchup-games SEASON SEASON --limit 400` at below-normal
priority; a process that writes no new game file for three minutes is killed with its children and started again
(scratch/2026-10-28_matchups/fetch_driver.py: one process stalled after about 600 requests).  Rerunnable: a game on
disk is not asked for again.

    .venv/Scripts/python -u scratch/2026-12-08_wing_defense/fetch_driver.py >> outputs/wing_defense/fetch.log 2>&1
"""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("A:/code/spmm")
SIDE_CONFIG = ROOT / "scratch/2026-12-08_wing_defense/config_side.yaml"
SIDE_RAW = ROOT / "data/matchups_refetch"
os.environ["OPENRAPM_CONFIG"] = str(SIDE_CONFIG)

from openrapm.data.config import load_config  # noqa: E402
from openrapm.data.dashboards import season_game_ids  # noqa: E402

SEASONS = range(2026, 2017, -1)
CHUNK = 400                 # games a process fetches before it exits; one stalled near 600
STALL_SECONDS = 180         # no new file for this long: the process is killed and started again
GIVE_UP = 3                 # launches in a row that add no game: the season's remaining games are reported, not retried
cfg = load_config()


def on_disk(season: int) -> set:
    return {path.stem for path in (SIDE_RAW / "dashboards/matchups/games" / str(season)).glob("*.parquet")}


def stamp() -> str:
    return time.strftime("%I:%M:%S %p")


def run_chunk(season: int) -> str:
    """One process, watched: 'done', 'failed' (some games answered errors) or 'stalled' (killed)."""
    command = [str(ROOT / ".venv/Scripts/python.exe"), "-u", "-m", "openrapm", "data", "matchup-games", str(season),
               str(season), "--limit", str(CHUNK)]
    process = subprocess.Popen(command, cwd=str(ROOT), creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    seen, last = len(on_disk(season)), time.time()
    while process.poll() is None:
        time.sleep(15)
        now = len(on_disk(season))
        if now > seen:
            seen, last = now, time.time()
        elif time.time() - last > STALL_SECONDS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            process.wait()
            return "stalled"
    return "done" if process.returncode == 0 else "failed"


for season in SEASONS:
    wanted = set(season_game_ids(cfg, season))
    idle = 0
    while idle < GIVE_UP:
        missing = len(wanted - on_disk(season))
        if not missing:
            break
        print(f"{stamp()} {season}: {missing} of {len(wanted)} games missing, a fresh process", flush=True)
        result = run_chunk(season)
        added = missing - len(wanted - on_disk(season))
        idle = 0 if added else idle + 1
        print(f"{stamp()} {season}: {result}, {added} games added", flush=True)
    print(f"{stamp()} {season}: finished, {len(wanted - on_disk(season))} games missing", flush=True)
print(f"{stamp()} matchup games done", flush=True)
