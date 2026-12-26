#!/bin/bash
# One experiment's full build and its readings (README.md, "The test that decides"): steps 1-3 with Box Adj in one run
# (`openrapm rate --setting test`), the candidate's own within-season folds for all thirty seasons, step 4 (`openrapm
# shrink --setting test`), step 5 (`openrapm swap --setting test`, off as shipped), then the three readings the owner
# judges on (2026-10-15: "too many tests ... within-season is truly the best metric, particularly WOWY"): check 151,
# the within-season WOWY test, which decides, with the noise control beside it; check 63, the year-over-year test,
# which guards it; and check 66, the 2026 top 20.  FULL_READINGS=1 adds the older readings (138, the second arm, 64,
# 90, 88, 70 + 73).  Everything not named is the incumbent's.
#   bash scripts/experiment_chain.sh NAME DEFENSIVE_TARGET ["EXTRA RATE FLAGS"]   (INC_NAME, BASE_FLAGS, SHRINK_TAG, SKIP_BUILD: see below)
#   bash scripts/experiment_chain.sh noise_control points_with_expected_opponent_threes_late_as_scored "--fold-assignment 1"
# Log: outputs/NAME_chain.log.  One build at a time.
# A reading that fails is logged and the chain goes on to the next (each reading stands alone); the last line of the
# log then names every reading that failed, and the chain exits with status 1.
cd "$(dirname "$0")/.."
# The morning job (scripts/daily_update.sh) has 5:50 to 7:30 AM to itself and holds a lock while it runs
# (scripts/daily_lock.sh): it rebuilds the stints, the season panel and the published tables this chain reads, so a
# chain started then waits, a minute at a time, and says so once.  MORNING_WAIT=0 starts at once.  A chain already
# running when the job starts is not stopped: start one early enough to end before 5:50 AM, or after 7:30.
. scripts/daily_lock.sh
if [ "${MORNING_WAIT:-1}" = "1" ]; then
  said=0
  while lock_held || morning_window; do
    [ "$said" = "1" ] || echo "waiting: the morning job holds its lock, or it is between 5:50 and 7:30 AM"
    said=1
    sleep 60
  done
fi
# the environment's python: .venv/Scripts/python on Windows, .venv/bin/python on macOS and Linux; PY=... overrides
if [ -z "$PY" ]; then PY=.venv/bin/python; [ -x .venv/Scripts/python ] && PY=.venv/Scripts/python; fi
# rate and folds split their seasons over up to 4 processes, as many as free memory holds (commands/parallel.py;
# the owner, 2026-10-21: "You can do whatever you want as long as it's faster"); OPENRAPM_JOBS=1 runs one
export OPENRAPM_JOBS=${OPENRAPM_JOBS:-4}
NAME=$1
TARGET=$2
EXTRA=${3:-}          # extra flags for `openrapm rate`, e.g. --fold-assignment 1 or --features <set>
LOG=outputs/${NAME}_chain.log
# The incumbent: experiment 152, poly152, adopted 2026-12-25 (notes/DECISIONS.md, "Experiment 152: adopted and
# published"): Box Adj's line on its 60 inputs and every product of two of them, its own folds poly152_early and
# poly152_within, its tables at the width settings shipped that day.  Its noise control noise_poly152
# (--fold-assignment 1): -0.005, z -0.71, 18 of 30, built 2026-12-25.  Each adoption
# names its build here; the earlier incumbents are in notes/DECISIONS.md and in git.  The incumbent's rate settings ride
# in BASE_FLAGS, BEFORE the experiment's own EXTRA flags, because the command line keeps the LAST occurrence of a flag:
# an experiment's --features or --booster-params wins.  The held-out audit pairs a candidate with the incumbent's
# 2017-2026 folds (AUDIT_REF).
INC_NAME=${INC_NAME:-poly152}
INC_SYSTEM=${INC_SYSTEM:-poly152}       # the incumbent's folds (<name>_early, <name>_within) for 151
CONTROL_NAME=${CONTROL_NAME:-noise_poly152}  # the noise control's folds (<name>_early, <name>_within) for 151
INC_FOLDS=${INC_FOLDS:-poly152_early,poly152_within}
AUDIT_REF=${AUDIT_REF:-${INC_SYSTEM}_within}     # the held-out audit's reference: the incumbent's own folds
INC=outputs/season_ratings_${INC_NAME}.parquet
BASE_FLAGS=${BASE_FLAGS:---booster-params lgb1_tune2 --features hustle_no_three_pct_self_creation_no_body}
[ -n "$NAME" ] && [ -n "$TARGET" ] || { echo "usage: scripts/experiment_chain.sh NAME TARGET [EXTRA RATE FLAGS]"; exit 1; }
# Every check the chain calls, looked for BEFORE the build: a missing one would otherwise surface only hours later.
READINGS="151_wowy 63_yoy 66_compare 64_consensus_report 70_tradeset 73_tradeloss 88_yoy_by_player 90_swap_test 138_heldout_audit"
for check in $READINGS; do
  [ -f scripts/checks/$check.py ] || { echo "scripts/checks/$check.py is missing; nothing was run"; exit 1; }
done
FAILED=""
reading() {            # reading LABEL SCRIPT [FLAGS...]: run one check into the log; a failure is noted, not fatal
  local label=$1; shift
  $PY -u "$@" >> $LOG 2>&1 || { echo "=== $(date) $label FAILED" >> $LOG; FAILED="$FAILED, $label"; }
}
# SKIP_BUILD=1: outputs/season_ratings_NAME_step3.parquet already exists -- start at the prior shrink.
# SHRINK_FLAGS: extra flags for `openrapm shrink`, e.g. "--fold-seasons 1997-2026 --nearest 8" (experiment 55).
# SWAP_FLAGS: extra flags for `openrapm swap`, e.g. "--applied-share 0" to leave step 4's ratings as they are
# (experiment 82, where the swaps' lesson moved into the second prior).
# DECIDER_FLAGS: extra flags for the within-season WOWY test (151).  The candidate's SHRINK_FLAGS reach it on their own since 2026-10-30
# (151 --shrink-flags), so it scores the step 4 the candidate was built with.
# SHRINK_TAG=<tag>: the within-season folds step 4's multipliers are read from, outputs/within/<tag>/ (default the
# incumbent's, INC_FOLDS; with OWN_FOLDS=1 the candidate's own, NAME_within).  `openrapm folds --tag <tag>` makes them.
# OWN_FOLDS=1 (the Robustness pass, 2026-10-08): save the candidate's boosters (--save-models NAME, every rated season),
# build its own within-season folds for 2017-2026 (`openrapm folds --tag NAME_within`), fit the prior shrink on them,
# and keep the table on the INCUMBENT's multipliers beside it (season_ratings_NAME_incmult) -- both are scored.  Then the
# held-out audit (138) compares the candidate's folds with the incumbent's (and with CONTROL_TAG's, the noise control's).
# The audit draws no null of its own: --threshold_from=audit_lgb_noonc_2017 reads the threshold (3.64) and each test's
# null spread from outputs/audit_lgb_noonc_2017_thresholds.json and outputs/csv/audit_lgb_noonc_2017_null.csv, the
# 400-draw career null of the 2017-2026 audit of experiment 45 (2026-10-08), so every candidate is judged on the same
# frozen yardstick.  Both files must exist in outputs/.
# FIRST_PASS=1: rate 2017-2026 only, its folds and the audit, and stop.  A later full run rates all
# thirty seasons in one run, REUSE=1, and keeps the boosters the first pass saved (outputs/prior_models_NAME.pkl).
# EARLY_FOLDS=1 (needs OWN_FOLDS=1, refuses FIRST_PASS=1): after the 2017-2026 folds and the audit, also the 1997-2016
# folds (`openrapm folds --seasons 1997-2016 --tag NAME_early`, about 22 minutes), and step 4 reads both folders
# (SHRINK_TAG NAME_early,NAME_within) by the shipped rule: each season's multipliers from its 8 nearest fold seasons.
# since 2026-10-15 every experiment builds its own folds for all thirty seasons: the within-season WOWY test (151)
# scores them.  FIRST_PASS=1 needs EARLY_FOLDS=0
OWN_FOLDS=${OWN_FOLDS:-1}
FIRST_PASS=${FIRST_PASS:-0}
EARLY_FOLDS=${EARLY_FOLDS:-1}
FULL_READINGS=${FULL_READINGS:-0}
CONTROL_TAG=${CONTROL_TAG:-}
# REUSE=1: go on from a name's files already on disk, a stopped run or FIRST_PASS's second half.  Without it a name is
# built once: with its boosters, folds, tables, log or readings on disk the chain stops before it starts (2026-10-30: a
# rerun under one name kept the first run's boosters and folds, since the rate step saves boosters only when there are
# none and `openrapm folds` skips every fold already written, so step 4 and check 151 read the old build while step 3
# and the year-over-year test read the new one; and the log, appended to, held both runs' readings).
REUSE=${REUSE:-0}
if [ "$REUSE" != "1" ]; then
  FOUND=""
  BUILT="outputs/prior_models_${NAME}.pkl outputs/within/${NAME}_within outputs/within/${NAME}_early outputs/season_ratings_${NAME}_step3.parquet"
  [ "${SKIP_BUILD:-0}" = "1" ] && BUILT=""      # SKIP_BUILD=1 starts from the step-3 table, made for it
  for f in $BUILT outputs/season_ratings_${NAME}.parquet $LOG outputs/yoy_${NAME}.parquet outputs/csv/wowy_${NAME}_seasons.csv; do
    [ -e "$f" ] && FOUND="$FOUND $f"
  done
  [ -z "$FOUND" ] || { echo "$NAME was built before:$FOUND.  Pick a new name, remove those, or REUSE=1 to go on from them"; exit 1; }
fi
if [ "$EARLY_FOLDS" = "1" ] && [ "$OWN_FOLDS" != "1" ]; then echo "EARLY_FOLDS=1 needs OWN_FOLDS=1"; exit 1; fi
if [ "$EARLY_FOLDS" = "1" ] && [ "$FIRST_PASS" = "1" ]; then echo "EARLY_FOLDS=1 rates all thirty seasons; FIRST_PASS=1 rates ten"; exit 1; fi
if [ "$EARLY_FOLDS" = "1" ]; then SHRINK_TAG=${SHRINK_TAG:-${NAME}_early,${NAME}_within}
elif [ "$OWN_FOLDS" = "1" ]; then SHRINK_TAG=${SHRINK_TAG:-${NAME}_within}; else SHRINK_TAG=${SHRINK_TAG:-$INC_FOLDS}; fi
SEASONS=1997-2026
[ "$FIRST_PASS" = "1" ] && SEASONS=2017-2026
# every run opens with this line: 101_log_run.py reads the log from the last one on, so a resumed run's readings win
echo "=== $(date) chain start: $NAME ($TARGET $EXTRA) REUSE=$REUSE SKIP_BUILD=${SKIP_BUILD:-0} SHRINK_FLAGS=${SHRINK_FLAGS:-} DECIDER_FLAGS=${DECIDER_FLAGS:-}" >> $LOG
if [ "${SKIP_BUILD:-0}" != "1" ]; then
  SAVE=""
  [ "$OWN_FOLDS" = "1" ] && [ ! -f outputs/prior_models_${NAME}.pkl ] && SAVE="--save-models ${NAME}"
  echo "=== $(date) rate $SEASONS ($TARGET $EXTRA)" >> $LOG
  $PY -u -m openrapm rate --setting test --defensive-target $TARGET $BASE_FLAGS $EXTRA --seasons $SEASONS --name $NAME $SAVE >> $LOG 2>&1 || exit 1
fi
if [ "$OWN_FOLDS" = "1" ]; then
  echo "=== $(date) the candidate's own within-season folds, 2017-2026 (tag ${NAME}_within)" >> $LOG
  $PY -u -m openrapm folds --models ${NAME} --base season_ratings_${NAME}_step3 --seasons 2017-2026 --tag ${NAME}_within >> $LOG 2>&1 || exit 1
  if [ "$FULL_READINGS" = "1" ]; then
    COMPARE="--reference=$AUDIT_REF"
    [ -n "$CONTROL_TAG" ] && COMPARE="$COMPARE --control=$CONTROL_TAG"
    echo "=== $(date) held-out audit against the incumbent's folds" >> $LOG
    $PY -u scripts/checks/138_heldout_audit.py --random=${NAME}_within --mult_tag=${NAME}_within $COMPARE --draws=0 --threshold_from=audit_lgb_noonc_2017 --out=audit_${NAME} >> $LOG 2>&1 || exit 1
  fi
fi
if [ "$EARLY_FOLDS" = "1" ]; then
  echo "=== $(date) the candidate's own within-season folds, 1997-2016 (tag ${NAME}_early)" >> $LOG
  $PY -u -m openrapm folds --models ${NAME} --base season_ratings_${NAME}_step3 --seasons 1997-2016 --tag ${NAME}_early >> $LOG 2>&1 || exit 1
fi
if [ "$FIRST_PASS" = "1" ]; then
  echo "=== $(date) first pass done" >> $LOG
  exit 0
fi
echo "=== $(date) prior shrink (multipliers from outputs/within/$SHRINK_TAG)" >> $LOG
# Candidates are judged without experiment 101's reading to a full season, against the incumbent's tables built the
# same way: it needs each system's own tenth folds, built once a candidate is adopted (notes/HANDOFF.md).
$PY -u -m openrapm shrink --base season_ratings_${NAME}_step3 --setting test --folds $SHRINK_TAG --extrapolate-folds= $SHRINK_FLAGS --name ${NAME} >> $LOG 2>&1 || exit 1
echo "=== $(date) swap adjustment" >> $LOG
$PY -u -m openrapm swap --base season_ratings_${NAME}_step4 --setting test --folds $SHRINK_TAG --extrapolate-folds= $SHRINK_FLAGS $SWAP_FLAGS --name ${NAME} --types >> $LOG 2>&1 || exit 1
if [ "$EARLY_FOLDS" = "1" ]; then
  echo "=== $(date) the decider: with or without you, stint by stint, on the held-back games (151)" >> $LOG
  if [ -n "${SHRINK_FLAGS:-}" ]; then
    reading "with or without you" scripts/checks/151_wowy.py --systems=${INC_SYSTEM},${CONTROL_NAME},${NAME} --ref=${INC_SYSTEM} --tag=${NAME} "--shrink-flags=${NAME}:${SHRINK_FLAGS}" $DECIDER_FLAGS
  else
    reading "with or without you" scripts/checks/151_wowy.py --systems=${INC_SYSTEM},${CONTROL_NAME},${NAME} --ref=${INC_SYSTEM} --tag=${NAME} $DECIDER_FLAGS
  fi
fi
echo "=== $(date) the guard: year-over-year" >> $LOG
reading "year-over-year" scripts/checks/63_yoy.py --rankings=${NAME}=outputs/season_ratings_${NAME}.parquet,incumbent=$INC --ref=incumbent --tag=${NAME} --splits=
echo "=== $(date) top 20" >> $LOG
reading "top 20" scripts/checks/66_compare.py incumbent=$INC ${NAME}=outputs/season_ratings_${NAME}.parquet --season=2026 --top=20 --yoy=outputs/yoy_${NAME}.parquet --ref=incumbent --open=0
if [ "$FULL_READINGS" != "1" ]; then
  [ -n "$FAILED" ] && { echo "=== $(date) chain done; these readings FAILED: ${FAILED#, }" >> $LOG; exit 1; }
  echo "=== $(date) chain done" >> $LOG
  exit 0
fi
if [ "$OWN_FOLDS" = "1" ]; then
  echo "=== $(date) the second arm: the incumbent's multipliers ($INC_FOLDS)" >> $LOG
  $PY -u -m openrapm shrink --base season_ratings_${NAME}_step3 --setting test --folds $INC_FOLDS --extrapolate-folds= --name ${NAME}_incmult >> $LOG 2>&1 || exit 1
  $PY -u -m openrapm swap --base season_ratings_${NAME}_incmult_step4 --setting test --folds $INC_FOLDS --extrapolate-folds= --name ${NAME}_incmult --types >> $LOG 2>&1 || exit 1
  reading "year-over-year, second arm" scripts/checks/63_yoy.py --rankings=${NAME}_incmult=outputs/season_ratings_${NAME}_incmult.parquet,incumbent=$INC --ref=incumbent --tag=${NAME}_incmult --splits=
fi
echo "=== $(date) consensus" >> $LOG
reading "consensus" scripts/checks/64_consensus_report.py outputs/season_ratings_${NAME}.parquet $INC
echo "=== $(date) swap test" >> $LOG
reading "swap test" scripts/checks/90_swap_test.py --rankings=incumbent=$INC,${NAME}=outputs/season_ratings_${NAME}.parquet --contexts=nofatigue --checks=0 --tag=${NAME}
echo "=== $(date) quality tiers, year-over-year" >> $LOG
reading "quality tiers" scripts/checks/88_yoy_by_player.py --cands=${NAME}=outputs/season_ratings_${NAME}.parquet --ref=incumbent=$INC --tag=${NAME}
echo "=== $(date) trade loss" >> $LOG
reading "trade set" scripts/checks/70_tradeset.py --rankings=outputs/season_ratings_${NAME}.parquet --team_effects=team --out=tradeset_${NAME}
reading "trade loss" scripts/checks/73_tradeloss.py --alphas=incumbent=outputs/tradeset_${INC_NAME}_alpha.parquet,${NAME}=outputs/tradeset_${NAME}_alpha.parquet --ref=incumbent
reading "trade loss by quality tier" scripts/checks/73_tradeloss.py --alphas=incumbent=outputs/tradeset_${INC_NAME}_alpha.parquet,${NAME}=outputs/tradeset_${NAME}_alpha.parquet --ref=incumbent --quality=$INC --tier=each
echo "=== $(date) trade loss, the candidate's alphas on its own defensive target (sensitivity)" >> $LOG
reading "trade set, own target" scripts/checks/70_tradeset.py --rankings=outputs/season_ratings_${NAME}.parquet --team_effects=team --target_def=$TARGET --out=tradeset_${NAME}_owntarget
reading "trade loss, own target" scripts/checks/73_tradeloss.py --alphas=incumbent=outputs/tradeset_${INC_NAME}_alpha.parquet,${NAME}=outputs/tradeset_${NAME}_owntarget_alpha.parquet --ref=incumbent
if [ -n "$FAILED" ]; then
  echo "=== $(date) chain done; these readings FAILED: ${FAILED#, }" >> $LOG
  exit 1
fi
echo "=== $(date) chain done" >> $LOG
