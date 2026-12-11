#!/usr/bin/env bash
# The noise control on the incumbent of experiment 151, noise_est151a: the chain with --fold-assignment 1 against
# est151a, on the shipped settings, which name the prior without height and weight and Box Adj on the estimate since
# the switch of 2026-12-11.
# One process below normal priority, so it can run beside a working day; it waits for the morning job's lock and
# its hours on its own (scripts/experiment_chain.sh).  After scratch/2026-12-08_wing_defense/noise_wing149.sh.
# Log: outputs/noise_est151a_chain.log; outputs/product151/noise_est151a.out says how it ended.
#     nohup bash scratch/2026-12-10_body_estimate/noise_est151a.sh > /dev/null 2>&1 &
cd /a/code/spmm || exit 1
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-1}
export INC_NAME=est151a INC_SYSTEM=est151a INC_FOLDS=est151a_early,est151a_within CONTROL_NAME=noise_est151a
OUT=outputs/product151/noise_est151a.out
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$OUT" 2>&1 \
    || echo "priority: could not be lowered" >> "$OUT"
fi
echo "=== $(date '+%F %I:%M:%S %p') start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS" >> "$OUT"
REUSE=${REUSE:-0} bash scripts/experiment_chain.sh noise_est151a points_with_expected_opponent_threes_late_as_scored \
    "--fold-assignment 1" >> "$OUT" 2>&1
echo "=== $(date '+%F %I:%M:%S %p') ended, status $?" >> "$OUT"
