#!/usr/bin/env bash
# Experiment 149's full build (the owner, 2026-12-09, through the question tool: "Run the full build (Recommended)", the
# option that read "One low-priority run on your machine, about 5 hours.  Nothing is published or adopted.  Afterward
# you get every season's top-rated player and WOSA leader beside the published ones, and the adopt-or-not call is
# yours."; notes/DECISIONS.md, "Experiment 149", The full build).  The published tables' build under a side name,
# product149, with Box Adj's two matchup inputs padded for a player of few matchup possessions (the side config
# config_wing149.yaml, read by every command that makes the two inputs).  Nothing here touches the published tables or
# the settings the morning job runs on: the line, the list of inputs, the folds and the early-column sums are named by
# flag, and config.yaml is not changed.  After product147.sh, which was stopped before its build.
#   1. pre-checks: the side config is config.yaml with the one key; 2017 rated alone on the repaired line is today's
#      row; the tenth folds a stopped run built with the two inputs in the list are today's before 2018
#   2. the early-column sums wing149_so_far, which a season in progress reads
#   3. the tenth folds wing149_k10: today's files of 1997-2017 copied, the build's own of 2018-2026
#   4. `openrapm build --name product149`: every season of 1997-2027 at the published setting
#   5. the comparison with the published tables as they stood at the start (leaders149.py)
# Below normal priority, one process.  A step whose marker is in outputs/wing149/done/ is skipped on a rerun.  No step
# starts between 2:30 and 7:30 AM: the morning job has the machine from 5:50 AM and the build takes three hours.
# Log: outputs/wing149/product149.log.
#     nohup bash scratch/2026-12-08_wing_defense/product149.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-08_wing_defense
DIR=outputs/wing149
mkdir -p "$DIR/done"
LOG=$DIR/product149.log
SIDE=A:/code/spmm/$HERE/config_wing149.yaml
NAME=wing149
OUT=product149
LINE=wing149_line
TARGET=points_with_expected_opponent_threes_late_as_scored
SHIPPED=hustle_no_three_pct_self_creation
LIST=context_types_no_age_team_zones_defence_only_matchups_centred
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
side() { OPENRAPM_CONFIG=$SIDE "$@"; }           # a command that pads a player of few matchup possessions
late() {
  local now; now=$(minutes)
  [ "$now" -ge 150 ] && [ "$now" -lt 450 ]
}

[ -f "$DIR/done/steps" ] || { echo "the test build wing149 has not finished"; exit 1; }
# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi

say "full build start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"
# the published tables as they stand now, for the comparison at the end; a rerun keeps the first copy
mkdir -p "$DIR/published_at_start"
for stem in product product_step3 product_step4; do
  [ -f "$DIR/published_at_start/season_ratings_$stem.parquet" ] || cp outputs/season_ratings_$stem.parquet "$DIR/published_at_start/" \
    || { say "FAILED the copy of the published tables"; exit 1; }
done
if [ ! -f "$DIR/done/full_preflight" ]; then
  late && { say "not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "pre-checks: the side config, the stopped run's tenth folds before 2018, and 2017 rated alone on $LINE"
  $PY -u $HERE/stitch149k10.py config >> "$LOG" 2>&1 || { say "FAILED the side config is not config.yaml with the one key"; exit 1; }
  $PY -u $HERE/stitch149k10.py check >> "$LOG" 2>&1 || { say "FAILED a tenth fold before 2018 is not today's"; exit 1; }
  rm -f outputs/season_ratings_pre149k_step3.parquet
  side $PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
      --features $SHIPPED --second-prior $LINE --second-prior-inputs $LIST --early-columns= --seasons 2017 \
      --name pre149k >> "$DIR/full_preflight.log" 2>&1 || { say "FAILED the pre-check's rate"; exit 1; }
  $PY -u $HERE/stitch148.py same pre149k 2017 >> "$LOG" 2>&1 || { say "FAILED 2017 on $LINE is not today's row"; exit 1; }
  touch "$DIR/done/full_preflight"; say "done the pre-checks"
fi
if [ ! -f "$DIR/done/so_far" ]; then
  late && { say "the early-column sums not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "the early-column sums ${NAME}_so_far on the padded inputs, beside the line $LINE"
  side $PY -u -m openrapm early-columns --folds looks_cut10_held,looks_cut25_held,looks_cut50_held \
      --tag ${NAME}_so_far --line $LINE --inputs $LIST >> "$DIR/so_far.log" 2>&1 || { say "FAILED the early-column sums"; exit 1; }
  $PY -u $HERE/stitch149k10.py so_far >> "$LOG" 2>&1 || { say "FAILED the early-column sums' check"; exit 1; }
  touch "$DIR/done/so_far"; say "the early-column sums done"
fi
if [ ! -f "$DIR/done/k10_copy" ]; then
  $PY -u $HERE/stitch149k10.py copy >> "$LOG" 2>&1 || { say "FAILED the copy of today's tenth folds of 1997-2017"; exit 1; }
  touch "$DIR/done/k10_copy"; say "today's tenth folds of 1997-2017 copied to ${NAME}_k10"
fi
if [ ! -f "$DIR/done/k10" ]; then
  late && { say "the tenth folds not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "the tenth folds of 2018-2026, which step 4 reads its multipliers to a full season with"
  side $PY -u -m openrapm folds --models $NAME --base season_ratings_${NAME}_step3 --seasons 2018-2026 \
      --tag ${NAME}_k10 --folds-per-repeat 10 --jobs 1 >> "$DIR/k10.log" 2>&1 || { say "FAILED the tenth folds"; exit 1; }
  $PY -u $HERE/stitch149k10.py padded >> "$LOG" 2>&1 || { say "FAILED the tenth folds do not read the padded inputs"; exit 1; }
  touch "$DIR/done/k10"; say "the tenth folds done"
fi
if [ ! -f "$DIR/done/$OUT" ]; then
  late && { say "the build not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "the full build of 1997-2027 at the published setting, under the name $OUT"
  side $PY -u -m openrapm build --name $OUT --second-prior $LINE --second-prior-inputs $LIST \
      --folds ${NAME}_early,${NAME}_within --extrapolate-folds ${NAME}_k10 --early-columns ${NAME}_so_far \
      > outputs/build_${OUT}.log 2>&1 || { say "FAILED the full build"; exit 1; }
  touch "$DIR/done/$OUT"; say "the full build done"
fi
$PY -u $HERE/leaders149.py > "$DIR/leaders149.log" 2>&1 || { say "FAILED the comparison with the published tables"; exit 1; }
say "full build finished"
