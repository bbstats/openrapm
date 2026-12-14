#!/usr/bin/env bash
# Step 3 of the court-factors check (2026-12-13): Box Adj's line refitted on the arena-corrected zone counts
# (court152_line) and on the placebo with corrections handed to the wrong arenas (court152p_line), on est151a's folds and
# boosters, one process each, side by side.  A season already written is not skipped: rerun from the start.
#     nohup bash scratch/2026-12-13_court_factors/lines152.sh > scratch/2026-12-13_court_factors/lines152.log 2>&1 &
cd /a/code/spmm || exit 1
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
HERE=A:/code/spmm/scratch/2026-12-13_court_factors
LIST=context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred
run() {
  OPENRAPM_CONFIG=$HERE/config_$1.yaml .venv/Scripts/python -u -m openrapm second-prior --models oncourt150_base \
    --folds est151a_base_early,est151a_base_within --tag $2 --target rating --inputs $LIST \
    > scratch/2026-12-13_court_factors/$2.log 2>&1 && echo "$(date '+%I:%M %p') $2 done" || echo "$(date '+%I:%M %p') $2 FAILED"
}
run court court152_line &
run placebo court152p_line &
wait
echo "$(date '+%I:%M %p') all done"
