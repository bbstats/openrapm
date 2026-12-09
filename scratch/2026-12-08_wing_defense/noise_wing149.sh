#!/usr/bin/env bash
# The noise control on the incumbent of experiment 149, noise_wing149: the chain with --fold-assignment 1 against
# wing149, on the shipped settings, which have named the line with the two matchup inputs since the switch (387f4b9).
# One process below normal priority, so it can run beside a working day; it waits for the morning job's lock and
# its hours on its own (scripts/experiment_chain.sh).  After scratch/2026-11-19_box_adj_reads/noise_rd143.sh.
# Log: outputs/noise_wing149_chain.log; outputs/wing149/noise_wing149.out says how it ended.
#     nohup bash scratch/2026-12-08_wing_defense/noise_wing149.sh > /dev/null 2>&1 &
cd /a/code/spmm || exit 1
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-1}
export INC_NAME=wing149 INC_SYSTEM=wing149 INC_FOLDS=wing149_early,wing149_within CONTROL_NAME=noise_wing149
OUT=outputs/wing149/noise_wing149.out
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$OUT" 2>&1 \
    || echo "priority: could not be lowered" >> "$OUT"
fi
echo "=== $(date '+%F %I:%M:%S %p') start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS" >> "$OUT"
REUSE=${REUSE:-0} bash scripts/experiment_chain.sh noise_wing149 points_with_expected_opponent_threes_late_as_scored \
    "--fold-assignment 1" >> "$OUT" 2>&1
echo "=== $(date '+%F %I:%M:%S %p') ended, status $?" >> "$OUT"
