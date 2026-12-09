#!/usr/bin/env bash
# Before experiment 147's rebuild (build147b.sh), two short runs that show its premise on the real build path, not on
# the stored sums alone:
#   1. 2015 rated in the test setting on the matchups list with the repair (second_prior.missing_columns): its step-3
#      table must be the incumbent's, outputs/season_ratings_rd143_step3.parquet, row for row
#   2. the incumbent's step 3 through today's step 4 and swap step on its own folds: must give the incumbent's table,
#      outputs/season_ratings_rd143.parquet, which is what gate147b.py compares the rebuild with
# One process, below normal priority, about ten minutes.  Log: outputs/wing147/preflight_b.log, last line PREFLIGHT ...
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
LOG=outputs/wing147/preflight_b.log
TARGET=points_with_expected_opponent_threes_late_as_scored
LIST=context_types_no_age_team_zones_defence_only_matchups_centred
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1
fi
echo "=== $(date '+%F %I:%M:%S %p') preflight start" >> "$LOG"
$PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
    --features hustle_no_three_pct_self_creation --second-prior wing147_line --second-prior-inputs $LIST \
    --early-columns= --seasons 2015 --name pre147b >> "$LOG" 2>&1 || { echo "PREFLIGHT FAILED: rate 2015" >> "$LOG"; exit 1; }
echo "=== $(date '+%F %I:%M:%S %p') 2015 rated" >> "$LOG"
$PY -u -m openrapm shrink --base season_ratings_rd143_step3 --setting test --folds rd143_early,rd143_within \
    --extrapolate-folds= --name pre147b_rd143 >> "$LOG" 2>&1 || { echo "PREFLIGHT FAILED: shrink" >> "$LOG"; exit 1; }
$PY -u -m openrapm swap --base season_ratings_pre147b_rd143_step4 --setting test --folds rd143_early,rd143_within \
    --extrapolate-folds= --name pre147b_rd143 --types >> "$LOG" 2>&1 || { echo "PREFLIGHT FAILED: swap" >> "$LOG"; exit 1; }
echo "=== $(date '+%F %I:%M:%S %p') the incumbent's step 4 and swap step again" >> "$LOG"
$PY -u scratch/2026-12-08_wing_defense/preflight147b.py >> "$LOG" 2>&1 || { echo "PREFLIGHT FAILED: the comparison" >> "$LOG"; exit 1; }
echo "PREFLIGHT PASSED $(date '+%I:%M:%S %p')" >> "$LOG"
