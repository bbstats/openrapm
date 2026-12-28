#!/usr/bin/env bash
# One command of experiment 155 below normal priority, 6 threads:  low.sh LOG COMMAND...
set -uo pipefail
cd /a/code/spmm || exit 1
LOG=$1; shift
mkdir -p "$(dirname "$LOG")"
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=${THREADS:-6} OPENBLAS_NUM_THREADS=${THREADS:-6} MKL_NUM_THREADS=${THREADS:-6}
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || echo "priority: could not be lowered" >> "$LOG"
fi
echo "=== $(date '+%F %I:%M:%S %p') start $* at $(git rev-parse --short HEAD)" >> "$LOG"
"$@" >> "$LOG" 2>&1
STATUS=$?
echo "=== $(date '+%F %I:%M:%S %p') end, status $STATUS" >> "$LOG"
exit $STATUS
