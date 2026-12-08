"""The unattended follow-up to the matchup download.

As each season's games are down (fetch_driver.py writes "<season>: finished, 0 games missing" to
outputs/wing_defense/fetch.log) its fold traits are built (06).  After the last season: reads 1 to 4 and 6 on the nine
seasons (09, 100 shuffled copies), the tail read (18) and read 5 (11).  One process at a time, each at low priority;
every step skips what is on disk, so this can be started again after a stop.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/16_after_fetch.py <pid of fetch_driver.py>

Its own lines go to stdout (start it with stdout sent to outputs/wing_defense/after_fetch.log); the last line is
"all reads done" or begins "stopped".
"""
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/wing_defense"
LOG = OUT / "fetch.log"
PYTHON = str(ROOT / ".venv/Scripts/python.exe")
SEASONS = (2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018)
ENV = dict(os.environ, PYTHONIOENCODING="utf-8")


def say(text: str) -> None:
    print(f"{time.strftime('%I:%M:%S %p')} {text}", flush=True)


def alive(pid: int) -> bool:
    listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return f" {pid} " in listed


def run(script: str, *args: str, log: str | None = None) -> None:
    command = [PYTHON, "-u", str(HERE / script), *args]
    if log is None:
        code = subprocess.run(command, cwd=str(ROOT), env=ENV,
                              creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS).returncode
    else:
        with open(OUT / log, "w", encoding="utf-8") as handle:
            code = subprocess.run(command, cwd=str(ROOT), env=ENV, stdout=handle, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS).returncode
    if code:
        say(f"stopped: {script} ended with code {code}")
        raise SystemExit(code)


def main() -> int:
    driver = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for season in SEASONS:
        while f" {season}: finished" not in LOG.read_text(encoding="utf-8", errors="replace"):
            text = LOG.read_text(encoding="utf-8", errors="replace")
            if "matchup games done" not in text and not alive(driver):
                say(f"stopped: the download is not running and {season} is not finished")
                return 2
            time.sleep(30)
        if f" {season}: finished, 0 games missing" not in LOG.read_text(encoding="utf-8", errors="replace"):
            say(f"stopped: {season} finished with games missing")
            return 3
        run("06_fold_traits.py", f"--first={season}", f"--last={season}")
    marker = OUT / "matchup_lean/full_run.marker"
    if not marker.exists():
        # the 2026 files on disk are the one-season test of 9:00 AM, their shuffled copies drawn from one season
        for name in ("real_2026.parquet", "null_2026.parquet"):
            (OUT / "matchup_lean" / name).unlink(missing_ok=True)
        marker.write_text(time.strftime("%Y-%m-%d %I:%M:%S %p"), encoding="utf-8")
    say("fold traits done; the matchup lean, nine seasons")
    run("09_matchup_lean.py", "--draws=100", log="matchup_lean_full.log")
    say("the tail read, nine seasons")
    run("18_tail_lean.py", "--draws=100", log="tail_lean_full.log")
    say("the mechanism read, nine seasons")
    run("11_mechanism.py", log="mechanism_full.log")
    say("all reads done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
