#!/usr/bin/env bash
# Experiment 155's two test builds, one after the other, below normal priority (notes/DECISIONS.md, "Experiment 155").
#   nohup bash scratch/2026-12-28_pairs_share/build155.sh > /dev/null 2>&1 &
# Each: the ratings on poly152's saved box-score prior at the pairs' share, then scripts/experiment_chain.sh from there at
# the old four width settings, then the year-over-year test against est151a.  A finished step leaves a marker in
# outputs/share155/done/ and is skipped by a rerun.  A build that could not end before the morning job is not started.
set -uo pipefail
cd /a/code/spmm || exit 1
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${OPENRAPM_JOBS:-2}
DIR=outputs/share155; DONE=$DIR/done; LOG=$DIR/driver.log
mkdir -p "$DONE"
[ -r /proc/$$/winpid ] && powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'"
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
step() {            # step MARKER COMMAND...: once, stopping the driver when it fails
  local mark=$1; shift
  [ -e "$DONE/$mark" ] && return 0
  say "$mark: start"
  "$@" >> "$LOG" 2>&1 || { say "$mark: FAILED"; exit 1; }
  touch "$DONE/$mark"; say "$mark: done"
}
PY=.venv/Scripts/python
OLD="--within-factors 0.7663,0.9968 --defence-factor 0.8682,2017:0.8704"
chain() {           # chain NAME: from the step-3 table on; REUSE=1 when the chain has begun before
  local reuse=0; [ -e "outputs/$1_chain.log" ] && reuse=1
  SKIP_BUILD=1 REUSE=$reuse SHRINK_FLAGS="$OLD" bash scripts/experiment_chain.sh "$1" points_with_expected_opponent_threes_late_as_scored
}
build() {           # build NAME SHARE
  local now=$((10#$(date +%H) * 60 + 10#$(date +%M)))
  if [ ! -e "$DONE/$1_chain" ] && [ $now -gt 255 ] && [ $now -lt 450 ]; then
    say "$1: not started after 4:15 AM, it could not end before the morning job"; exit 0
  fi
  step "$1_rate" env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    $PY -u scratch/2026-12-28_pairs_share/rate_saved.py "$2" "$1"
  step "$1_chain" chain "$1"
  step "$1_yoy_est151a" $PY -u scripts/checks/63_yoy.py --ref=incumbent --tag="$1_vs_est151a" --splits= \
    "--rankings=$1=outputs/season_ratings_$1.parquet,incumbent=outputs/season_ratings_est151a.parquet"
}
say "driver start at $(git rev-parse --short HEAD)"
build share155a 0.9
build share155b 0.8
say "driver done"
