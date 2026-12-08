#!/usr/bin/env bash
# Experiment 147's test build (notes/DECISIONS.md, "Experiment 147"; the owner, 2026-12-08: "Test both inputs
# (Recommended)"), after scratch/2026-11-19_box_adj_reads/build143.sh:
#   1. Box Adj's line on the list with the two matchup inputs on defense, wing147_line, from rebuilt_base's held-back
#      games
#   2. its check against the screen: the screen's sums, today's line's, and the formula's -0.085 over 2018-2026
#   3. the chain against rd143, noise_rd143 beside it (the chain's defaults), the early columns off (their sums were
#      written for today's list, and no finished season reads them)
#   4. is anything but Box Adj different from the incumbent's build of 2026-11-19: the box-score prior of every fold
#   5. the year-over-year test with each side's width matched to the incumbent's
# One process at a time, below normal priority (the owner approved "one low-priority run" for the daytime); JOBS=4
# asks for the chain's usual four.  A step whose marker is in outputs/wing147/done/ is skipped on a rerun; a chain
# stopped half way goes on with REUSE=1.
# Log: outputs/wing147/driver.log; the chain writes outputs/wing147_chain.log.
#     nohup bash scratch/2026-12-08_wing_defense/build147.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8
HERE=scratch/2026-12-08_wing_defense
DIR=outputs/wing147
mkdir -p "$DIR/done"
LOG=$DIR/driver.log
TARGET=points_with_expected_opponent_threes_late_as_scored
LIST=context_types_no_age_team_zones_defence_only_matchups_centred
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi

say "driver start, $(git rev-parse --short HEAD), JOBS=${JOBS:-1}"
if [ ! -f "$DIR/done/line" ]; then
  say "start line"
  $PY -u -m openrapm second-prior --models rebuilt_base --folds rebuilt_base_early,rebuilt_base_within \
      --tag wing147_line --target rating --inputs $LIST >> "$LOG" 2>&1 || { say "FAILED line"; exit 1; }
  touch "$DIR/done/line"; say "done line"
fi
if [ ! -f "$DIR/done/check" ]; then
  $PY -u $HERE/line147_check.py >> "$LOG" 2>&1 || { say "FAILED check"; exit 1; }
  touch "$DIR/done/check"; say "done check"
fi
if [ ! -f "$DIR/done/wing147" ]; then
  reuse=0; [ -e outputs/wing147_chain.log ] && reuse=1
  say "start chain REUSE=$reuse"
  REUSE=$reuse OPENRAPM_JOBS=${JOBS:-1} bash scripts/experiment_chain.sh wing147 $TARGET \
      "--second-prior wing147_line --second-prior-inputs $LIST --early-columns="
  status=$?
  if ! tail -n 1 outputs/wing147_chain.log | grep -q "chain done"; then say "FAILED wing147: the build stopped"; exit 1; fi
  [ $status -eq 0 ] || say "wing147: a reading failed, see the last line of outputs/wing147_chain.log"
  touch "$DIR/done/wing147"; say "done wing147"
fi
if [ ! -f "$DIR/done/drift" ]; then
  say "start drift"
  $PY -u $HERE/drift147.py >> "$LOG" 2>&1 || say "drift: the box-score prior differs from the incumbent's build, see above"
  touch "$DIR/done/drift"; say "done drift"
fi
if [ ! -f "$DIR/done/matched" ]; then
  say "start matched"
  $PY -u $HERE/matched147.py >> "$LOG" 2>&1 || { say "FAILED matched"; exit 1; }
  $PY -u scripts/checks/63_yoy.py --rankings=matched147=outputs/season_ratings_matched147.parquet,incumbent=outputs/season_ratings_rd143.parquet \
      --ref=incumbent --tag=matched147 --splits= >> "$LOG" 2>&1 || { say "FAILED matched year over year"; exit 1; }
  touch "$DIR/done/matched"; say "done matched"
fi
say "driver finished"
