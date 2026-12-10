#!/usr/bin/env bash
# Experiment 150, the readings after the build (notes/DECISIONS.md, "Experiment 150"): waits for build150.sh to log
# "driver finished", then runs, one process below normal priority:
#   1. split150.py      the cost split from the lines' saved sums, both orders
#   2. leaders150.py    every season's top-rated player, the 2026 and 2026-27 top 20, who moves by listed height
#   3. lean150.py       big men's held-back lean on oncourt150, then paired with wing149
#   4. screen150.py     the stand-ins as Box Adj inputs beside shuffled copies: prepare, build, read
# A step whose marker is in outputs/oncourt150/done/ is skipped on a rerun.  The driver gone without logging "driver
# finished" stops it; a reading the driver logged FAILED and went past does not.  Log: outputs/oncourt150/after150.log, each reading's output in
# outputs/oncourt150/after_<step>.log.
#     nohup bash scratch/2026-12-10_no_body/after150.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-10_no_body
DIR=outputs/oncourt150
LOG=$DIR/after150.log
DRIVER=$DIR/driver.log
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
late() { local now; now=$(minutes); [ "$now" -ge 270 ] && [ "$now" -lt 450 ]; }
run() {                                           # run MARKER python-arguments...
  local name=$1; shift
  [ -f "$DIR/done/after_$name" ] && { say "skip $name"; return 0; }
  late && { say "$name not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "start $name"
  if $PY -I -u "$@" > "$DIR/after_$name.log" 2>&1; then touch "$DIR/done/after_$name"; say "done $name"
  else say "FAILED $name, see $DIR/after_$name.log"; return 1; fi
}

if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
say "waiting for the build to finish"
until grep -q "driver finished" "$DRIVER" 2>/dev/null; do
  if [ "$(ps -ef 2>/dev/null | grep -c '[b]uild150.sh')" -eq 0 ] && ! grep -q "driver finished" "$DRIVER" 2>/dev/null; then
    sleep 60
    grep -q "driver finished" "$DRIVER" 2>/dev/null || { say "stopped: the build is not running and did not finish"; exit 1; }
  fi
  sleep 120
done
say "the build finished; readings start, $(git rev-parse --short HEAD)"
run split $HERE/split150.py
run leaders $HERE/leaders150.py
run lean $HERE/lean150.py --build oncourt150 && run lean_compare $HERE/lean150.py --compare wing149,oncourt150
run screen_prepare $HERE/screen150.py prepare \
  && run screen_build $HERE/screen150.py build \
  && run screen_read $HERE/screen150.py read
say "readings finished"
