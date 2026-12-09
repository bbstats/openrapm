#!/usr/bin/env bash
# The reads that follow experiment 147's rebuild once its chain and gate are done (build147b.sh), all read-only, one
# process, below normal priority, about fifteen minutes:
#   1. the rebuild's folds beside the first build's (2018 on) and today's (before 2018)
#   2. the year-over-year test split by the predicting season, as built and at matched width
#   3. whole teams' moves and the three made-up tables, each through check 63
# Log: outputs/wing147/after_b.log, last line AFTER DONE or AFTER FAILED.
#     nohup bash scratch/2026-12-08_wing_defense/after147b.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8
HERE=scratch/2026-12-08_wing_defense
LOG=outputs/wing147/after_b.log
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1
fi
failed=""
echo "=== $(date '+%F %I:%M:%S %p') the folds" >> "$LOG"
$PY -u $HERE/samefolds147b.py --name wing147b >> "$LOG" 2>&1 || failed="$failed folds"
echo "=== $(date '+%F %I:%M:%S %p') year over year by the predicting season" >> "$LOG"
$PY -u $HERE/yoy147.py wing147b matched147b >> "$LOG" 2>&1 || failed="$failed yoy"
echo "=== $(date '+%F %I:%M:%S %p') whole teams' moves and the made-up tables" >> "$LOG"
$PY -u $HERE/teamshift147.py --name wing147b >> "$LOG" 2>&1 || failed="$failed teamshift"
if [ -n "$failed" ]; then echo "AFTER FAILED:$failed $(date '+%I:%M:%S %p')" >> "$LOG"; exit 1; fi
echo "AFTER DONE $(date '+%I:%M:%S %p')" >> "$LOG"
