#!/usr/bin/env bash
# Experiment 154: build, score, read; one process below normal priority, 6 threads.  Log: outputs/direct/offcourt154/run.log.
# A season already written is skipped, so running it again goes on where it stopped.
set -uo pipefail
cd /a/code/spmm || exit 1
mkdir -p outputs/direct/offcourt154
LOG=outputs/direct/offcourt154/run.log
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || echo "priority: could not be lowered" >> "$LOG"
fi
for STEP in build score read; do
  echo "=== $(date '+%F %I:%M:%S %p') $STEP at $(git rev-parse --short HEAD)" >> "$LOG"
  .venv/Scripts/python -u scratch/2026-12-27_offcourt/offcourt.py $STEP >> "$LOG" 2>&1 || { echo "=== FAILED $STEP" >> "$LOG"; exit 1; }
done
echo "=== $(date '+%F %I:%M:%S %p') done" >> "$LOG"
