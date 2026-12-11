#!/usr/bin/env bash
# Experiment 151's full build (the owner, 2026-12-11, through the question tool: "Adopt and publish both
# (Recommended)", the option that read "About 7 hours as one low-priority process, then the publish.  Height and
# weight leave every model and Similarity, and the estimate goes into Box Adj."; notes/DECISIONS.md, "Experiment 151:
# adopted").  The published tables' build under a side name, product151: the box-score prior without height and
# weight, Box Adj on the estimate's list and line.  Every season of 1997-2027 is rebuilt; no row is kept from an older
# build.  Nothing here touches the published tables or the settings the morning job runs on: the prior's list, the
# line, Box Adj's list, the folds and the early-column sums are named by flag, and config.yaml is not changed.  After
# scratch/2026-12-08_wing_defense/product149.sh.
#   1. the side config config_product151.yaml and the side panel outputs/product151/season_panel.parquet, the
#      morning's panel with the estimate filled (panel151p.py)
#   2. pre-check: 2019 rated alone at the test setting under the side config is the test build est151a's step-3 row
#   3. the tenth folds est151a_k10 of 1997-2026, which step 4 reads its multipliers to a full season with
#   4. `openrapm build --name product151`: every season of 1997-2027 at the published setting
#   5. the comparison with the published tables as they stood at the start (leaders151p.py)
# Below normal priority, one process.  A step whose marker is in outputs/product151/done/ is skipped on a rerun.  No
# step starts between 2:30 and 7:30 AM: the morning job has the machine from 5:50 AM.
# Log: outputs/product151/product151.log.
#     nohup bash scratch/2026-12-10_body_estimate/product151.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-10_body_estimate
DIR=outputs/product151
mkdir -p "$DIR/done"
LOG=$DIR/product151.log
SIDE=A:/code/spmm/$HERE/config_product151.yaml
NAME=est151a
OUT=product151
LINE=est151a_line
TARGET=points_with_expected_opponent_threes_late_as_scored
PRIOR_SET=hustle_no_three_pct_self_creation_no_body
LIST=context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
side() { OPENRAPM_CONFIG=$SIDE "$@"; }           # a command that reads the panel with the estimate filled
late() {
  local now; now=$(minutes)
  [ "$now" -ge 150 ] && [ "$now" -lt 450 ]
}

for need in outputs/season_ratings_${NAME}_step3.parquet outputs/prior_models_${NAME}.pkl \
            outputs/within/${NAME}_early outputs/within/${NAME}_within outputs/second_prior/$LINE \
            outputs/early_columns/${NAME}_so_far; do
  [ -e "$need" ] || { echo "$need is missing: the test build est151a has not finished"; exit 1; }
done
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
if [ ! -f "$DIR/done/panel" ]; then
  say "the side config and the side panel"
  $PY -I -u $HERE/panel151p.py config >> "$LOG" 2>&1 || { say "FAILED the side config"; exit 1; }
  $PY -I -u $HERE/panel151p.py panel >> "$LOG" 2>&1 || { say "FAILED the side panel"; exit 1; }
  touch "$DIR/done/panel"; say "done the side config and the side panel"
fi
if [ ! -f "$DIR/done/preflight" ]; then
  late && { say "not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "pre-check: 2019 rated alone at the test setting under the side config, against $NAME's step 3"
  rm -f outputs/season_ratings_pre151p_step3.parquet
  side $PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
      --features $PRIOR_SET --early-columns= --second-prior $LINE --second-prior-inputs $LIST --seasons 2019 \
      --name pre151p >> "$DIR/preflight.log" 2>&1 || { say "FAILED the pre-check's rate"; exit 1; }
  $PY -I -u scratch/2026-12-10_no_body/same150.py pre151p $NAME 2019 >> "$LOG" 2>&1 \
    || { say "FAILED 2019 under the side config is not $NAME's row; stop and look"; exit 1; }
  touch "$DIR/done/preflight"; say "done the pre-check"
fi
if [ ! -f "$DIR/done/k10" ]; then
  late && { say "the tenth folds not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "the tenth folds ${NAME}_k10 of 1997-2026, which step 4 reads its multipliers to a full season with"
  side $PY -u -m openrapm folds --models $NAME --base season_ratings_${NAME}_step3 --seasons 1997-2026 \
      --tag ${NAME}_k10 --folds-per-repeat 10 --jobs 1 >> "$DIR/k10.log" 2>&1 || { say "FAILED the tenth folds"; exit 1; }
  $PY -I -u $HERE/panel151p.py k10 >> "$LOG" 2>&1 || { say "FAILED the tenth folds do not carry the estimate"; exit 1; }
  touch "$DIR/done/k10"; say "the tenth folds done"
fi
if [ ! -f "$DIR/done/$OUT" ]; then
  late && { say "the build not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "the full build of 1997-2027 at the published setting, under the name $OUT"
  side $PY -u -m openrapm build --name $OUT --features $PRIOR_SET --second-prior $LINE --second-prior-inputs $LIST \
      --folds ${NAME}_early,${NAME}_within --extrapolate-folds ${NAME}_k10 --early-columns ${NAME}_so_far \
      > outputs/build_${OUT}.log 2>&1 || { say "FAILED the full build"; exit 1; }
  touch "$DIR/done/$OUT"; say "the full build done"
fi
if [ -f $HERE/leaders151p.py ]; then
  $PY -I -u $HERE/leaders151p.py > "$DIR/leaders151p.log" 2>&1 || { say "FAILED the comparison with the published tables"; exit 1; }
else
  say "leaders151p.py is not written yet: the comparison is run by hand"
fi
say "full build finished"
