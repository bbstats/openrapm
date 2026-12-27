#!/usr/bin/env bash
# Experiment 153's first read, one process below normal priority, 6 threads.  Log: outputs/direct/quiet153/run.log.
# A season already written is skipped, so running it again goes on where it stopped.  Arguments go to arms.py.
set -uo pipefail
cd /a/code/spmm || exit 1
mkdir -p outputs/direct/quiet153
LOG=outputs/direct/quiet153/run.log
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || echo "priority: could not be lowered" >> "$LOG"
fi
echo "=== $(date '+%F %I:%M:%S %p') start arms.py $* at $(git rev-parse --short HEAD)" >> "$LOG"
.venv/Scripts/python -u scratch/2026-12-26_quiet_pairs/arms.py "$@" >> "$LOG" 2>&1
STATUS=$?
echo "=== $(date '+%F %I:%M:%S %p') end, status $STATUS" >> "$LOG"
exit $STATUS
