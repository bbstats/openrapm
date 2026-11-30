cd /a/code/spmm
for cut in 25 10 50; do
  .venv/Scripts/python -m openrapm folds --models rebuilt_base --base season_ratings_rebuilt_base_step3 --seasons 1997-2026 --tag looks_cut$cut --cut 0.$cut --jobs 1 > outputs/direct/looks/logs/folds_cut$cut.log 2>&1
  echo "cut $cut exit $?" >> outputs/direct/looks/logs/date_folds.done
done
