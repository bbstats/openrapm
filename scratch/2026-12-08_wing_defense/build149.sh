#!/usr/bin/env bash
# Experiment 149 (the owner, 2026-12-09, through the question tool: "Box Adj, repaired (Recommended)";
# notes/DECISIONS.md, "Experiment 149"): experiment 147's two matchup inputs in Box Adj's line with a player of few
# matchup possessions padded on both (config key matchup_defence_few_possessions: padded, read from the side config
# config_wing149.yaml), against today's build rd143 and the build before the repair, wing147b.
#   1. a preflight with the key unset: 2019 rated alone on wing147_line must be wing147b's step-3 rows
#   2. Box Adj's line on the padded inputs, wing149_line, all thirty seasons, and its check against wing147_line
#   3. the arm wing149: 2018-2026 rated with that line, the seasons before 2018 today's rows and fold files
#      (stitch148.py; wing147b's are today's to 6e-13), its own folds of 2018-2026, step 4 and the swap step
#   4. the readings against rd143: checks 151, 63 and 66; the year-over-year test at matched width, the leaders, the
#      study's held-back leans, and the registered readings in one place (read149.py)
# Below normal priority, one process (a daytime run).  A step whose marker is in outputs/wing149/done/ is skipped on a
# rerun.  Log: outputs/wing149/driver.log; the build writes outputs/wing149/wing149_build.log.
#     nohup bash scratch/2026-12-08_wing_defense/build149.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=${JOBS:-1}
HERE=scratch/2026-12-08_wing_defense
DIR=outputs/wing149
mkdir -p "$DIR/done"
LOG=$DIR/driver.log
SIDE=A:/code/spmm/$HERE/config_wing149.yaml
NAME=wing149
LINE=wing149_line
BEFORE=wing147b
TARGET=points_with_expected_opponent_threes_late_as_scored
SHIPPED=hustle_no_three_pct_self_creation
LIST=context_types_no_age_team_zones_defence_only_matchups_centred
INC=outputs/season_ratings_rd143.parquet
BUILD=$DIR/${NAME}_build.log
READINGS=$DIR/${NAME}_readings.log
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
minutes() { echo $((10#$(date +%H) * 60 + 10#$(date +%M))); }
side() { OPENRAPM_CONFIG=$SIDE "$@"; }           # a command that pads a player of few matchup possessions
late() {                                          # no build step is started between 4:30 and 7:30 AM
  local now; now=$(minutes)
  [ "$now" -ge 270 ] && [ "$now" -lt 450 ]
}

# this shell below normal priority; every process it starts takes the same class (Windows)
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi

say "driver start, $(git rev-parse --short HEAD), OPENRAPM_JOBS=$OPENRAPM_JOBS"
if [ ! -f "$DIR/done/preflight" ]; then
  late && { say "not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "preflight: 2019 rated alone with the key unset, on wing147_line and its list"
  rm -f outputs/season_ratings_pre149_step3.parquet
  $PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
      --features $SHIPPED --second-prior wing147_line --second-prior-inputs $LIST --early-columns= --seasons 2019 \
      --name pre149 >> "$DIR/preflight.log" 2>&1 || { say "FAILED the preflight's rate"; exit 1; }
  $PY -u $HERE/stitch149.py same pre149 2019 >> "$LOG" 2>&1 || { say "FAILED the preflight: 2019 is not $BEFORE's"; exit 1; }
  touch "$DIR/done/preflight"; say "done preflight"
fi
if [ ! -f "$DIR/done/line" ]; then
  late && { say "the line not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "Box Adj's line on the padded inputs, $LINE"
  side $PY -u -m openrapm second-prior --models rebuilt_base --folds rebuilt_base_early,rebuilt_base_within \
      --tag $LINE --target rating --inputs $LIST >> "$DIR/line.log" 2>&1 || { say "FAILED the line"; exit 1; }
  $PY -u $HERE/line149_check.py >> "$LOG" 2>&1 || { say "FAILED the line's check against wing147_line"; exit 1; }
  touch "$DIR/done/line"; say "done the line"
fi
if [ ! -f "$DIR/done/rate" ]; then
  late && { say "rate not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "$NAME: rate 2018-2026 with $LINE"
  side $PY -u -m openrapm rate --setting test --defensive-target $TARGET --booster-params lgb1_tune2 \
      --features $SHIPPED --second-prior $LINE --second-prior-inputs $LIST --early-columns= --seasons 2018-2026 \
      --name ${NAME}_own --save-models $NAME >> "$BUILD" 2>&1 || { say "FAILED $NAME: rate"; exit 1; }
  touch "$DIR/done/rate"; say "$NAME: rated"
fi
if [ ! -f "$DIR/done/stitch" ]; then
  $PY -u $HERE/stitch148.py table $NAME >> "$LOG" 2>&1 || { say "FAILED $NAME: the step-3 table"; exit 1; }
  $PY -u $HERE/stitch148.py folds $NAME >> "$LOG" 2>&1 || { say "FAILED $NAME: today's fold files"; exit 1; }
  touch "$DIR/done/stitch"; say "$NAME: the seasons before 2018 are today's rows and fold files"
fi
if [ ! -f "$DIR/done/folds" ]; then
  late && { say "folds not started: the morning job has the machine from 5:50 AM"; exit 1; }
  say "$NAME: its own folds, 2018-2026"
  side $PY -u -m openrapm folds --models $NAME --base season_ratings_${NAME}_step3 --seasons 2018-2026 \
      --tag ${NAME}_within >> "$BUILD" 2>&1 || { say "FAILED $NAME: folds"; exit 1; }
  touch "$DIR/done/folds"; say "$NAME: folds done"
fi
if [ ! -f "$DIR/done/steps" ]; then
  side $PY -u -m openrapm shrink --base season_ratings_${NAME}_step3 --setting test \
      --folds ${NAME}_early,${NAME}_within --extrapolate-folds= --name $NAME >> "$BUILD" 2>&1 \
      || { say "FAILED $NAME: step 4"; exit 1; }
  side $PY -u -m openrapm swap --base season_ratings_${NAME}_step4 --setting test \
      --folds ${NAME}_early,${NAME}_within --extrapolate-folds= --name $NAME --types >> "$BUILD" 2>&1 \
      || { say "FAILED $NAME: the swap step"; exit 1; }
  touch "$DIR/done/steps"; say "$NAME: step 4 and the swap step done"
fi
if [ ! -f "$DIR/done/readings" ]; then
  say "$NAME: the readings against rd143"
  $PY -u scripts/checks/151_wowy.py --systems=rd143,noise_rd143,$BEFORE,$NAME --ref=rd143 --tag=$NAME \
      >> "$READINGS" 2>&1 || say "$NAME: check 151 FAILED"
  $PY -u scripts/checks/63_yoy.py --rankings=$NAME=outputs/season_ratings_$NAME.parquet,incumbent=$INC \
      --ref=incumbent --tag=$NAME --splits= >> "$READINGS" 2>&1 || say "$NAME: check 63 FAILED"
  $PY -u scripts/checks/66_compare.py incumbent=$INC $NAME=outputs/season_ratings_$NAME.parquet --season=2026 \
      --top=20 --yoy=outputs/yoy_$NAME.parquet --ref=incumbent --open=0 >> "$READINGS" 2>&1 || say "$NAME: check 66 FAILED"
  touch "$DIR/done/readings"; say "$NAME: readings done"
fi
if [ ! -f "$DIR/done/compare" ]; then
  say "the year-over-year test at matched width and the leaders"
  $PY -u $HERE/matched147.py $NAME matched_$NAME >> "$DIR/compare.log" 2>&1 || say "matched width FAILED"
  $PY -u scripts/checks/63_yoy.py --rankings=matched_$NAME=outputs/season_ratings_matched_$NAME.parquet,incumbent=$INC \
      --ref=incumbent --tag=matched_$NAME --splits= >> "$DIR/compare.log" 2>&1 || say "check 63 at matched width FAILED"
  $PY -u $HERE/yoy147.py $NAME matched_$NAME >> "$DIR/compare.log" 2>&1 || say "the 16 readings FAILED"
  side $PY -u $HERE/leaders147.py --new $NAME --out 149 >> "$DIR/compare.log" 2>&1 || say "the leaders' comparison FAILED"
  touch "$DIR/done/compare"; say "the comparisons done"
fi
if [ ! -f "$DIR/done/lean" ]; then
  say "the study's held-back leans: today's, the build before the repair and the repaired one"
  for name in $BEFORE $NAME; do
    $PY -u $HERE/05_extract.py --folds $name --out outputs/wing_defense/stints_$name --first=2018 --last=2026 \
        >> "$DIR/lean.log" 2>&1 || say "the held-back stints of $name FAILED"
  done
  $PY -u $HERE/lean147.py --arms today,before,repaired --add-arm before=stints_$BEFORE:$BEFORE \
      --add-arm repaired=stints_$NAME:$NAME --out lean149_seasons.csv >> "$DIR/lean.log" 2>&1 \
      && touch "$DIR/done/lean" || say "the leans FAILED"
fi
$PY -u $HERE/read149.py >> "$LOG" 2>&1 || say "the reading failed or the folds do not read the padded inputs, see above"
say "driver finished"
