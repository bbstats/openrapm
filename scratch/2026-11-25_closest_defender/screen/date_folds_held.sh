# The three early fold sets as the season in progress is rated: prior scales held at the 8 nearest finished seasons'
# mean through a quarter of the season, then a straight line to the fold's own by three quarters (experiment 109).
#   bash scratch/2026-11-25_closest_defender/screen/date_folds_held.sh
cd /a/code/spmm
L=outputs/direct/looks/logs
for cut in 25 10 50; do
  .venv/Scripts/python -m openrapm folds --models rebuilt_base --base season_ratings_rebuilt_base_step3 \
    --seasons 1997-2026 --tag looks_cut${cut}_held --cut 0.$cut \
    --hold-prior-scale season_ratings_rebuilt_base_step3 --blend-through 0.75 --blend-from 0.25 --jobs 1 \
    > $L/folds_cut${cut}_held.log 2>&1
  echo "cut $cut exit $?" >> $L/date_folds_held.done
done
