#!/usr/bin/env bash
# Experiment 149, the season so far (notes/DECISIONS.md, "The season so far, a reading added before the verdict is
# asked"): each season of 2018-2026 rated from its first 10%, 25% and 50% and scored on the rest, with the two matchup
# inputs padded (wing149, the side config) and as today's build rates a season in progress (rd143), both by this
# checkout's code and with the flags of experiment 146's published arm (scratch/2026-11-30_early_build/gap_arm.sh).
# One fold a season, one process below normal priority, about 30 minutes.  A step whose marker is in
# outputs/wing149/done/ is skipped on a rerun.  Log: outputs/wing149/early149.log.
#     nohup bash scratch/2026-12-08_wing_defense/early149.sh > /dev/null 2>&1 &
set -uo pipefail
cd /a/code/spmm || exit 1
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=scratch/2026-12-08_wing_defense
DIR=outputs/wing149
mkdir -p "$DIR/done"
LOG=$DIR/early149.log
SIDE=A:/code/spmm/$HERE/config_wing149.yaml
say() { echo "=== $(date '+%F %I:%M:%S %p') $*" >> "$LOG"; }
side() { OPENRAPM_CONFIG=$SIDE "$@"; }           # a command that pads a player of few matchup possessions
so_far() {                                        # NAME CUT: the boosters NAME, each season from its first CUT%
  $PY -u -m openrapm folds --models $1 --base season_ratings_$1_step3 --seasons 2018-2026 --tag $1_cut$2 \
      --cut 0.$2 --hold-prior-scale season_ratings_$1_step3 --blend-through 0.75 --blend-from 0.25 \
      --early-columns $1_so_far --early-columns-set missed_games --jobs 1
}

[ -f "$DIR/done/product149" ] || { echo "the full build has not finished"; exit 1; }
if [ -r /proc/$$/winpid ]; then
  powershell -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" >> "$LOG" 2>&1 \
    || say "priority: could not be lowered"
fi
say "season so far start, $(git rev-parse --short HEAD)"
for cut in 25 10 50; do
  if [ ! -f "$DIR/done/cut${cut}_new" ]; then
    say "the two inputs: each season of 2018-2026 from its first ${cut}%"
    side so_far wing149 $cut >> "$DIR/early149_folds.log" 2>&1 || { say "FAILED the two inputs' folds at ${cut}%"; exit 1; }
    touch "$DIR/done/cut${cut}_new"
  fi
  if [ ! -f "$DIR/done/cut${cut}_today" ]; then
    say "today's: each season of 2018-2026 from its first ${cut}%"
    so_far rd143 $cut >> "$DIR/early149_folds.log" 2>&1 || { say "FAILED today's folds at ${cut}%"; exit 1; }
    $PY -u $HERE/early149_same.py $cut >> "$LOG" 2>&1 || say "note: rd143_cut$cut is not experiment 146's early_gap_cut$cut, see above"
    touch "$DIR/done/cut${cut}_today"
  fi
  if [ ! -f "$DIR/done/cut${cut}_score" ]; then
    say "the within-season test at ${cut}%"
    $PY -u scripts/checks/151_wowy.py --systems=today=rd143_cut$cut,new=wing149_cut$cut --ref=today \
        --step4-from=today:rd143,new:wing149 --first=2018 --last=2026 --tag=wing149_cut$cut \
        >> "$DIR/early149_score.log" 2>&1 || { say "FAILED the score at ${cut}%"; exit 1; }
    touch "$DIR/done/cut${cut}_score"
  fi
done
say "season so far finished"
