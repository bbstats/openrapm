# Rebuild the candidates and sums of seasons whose dribble and touch files landed after the first pass.
#   bash scratch/2026-11-25_closest_defender/screen/refresh.sh 2021,2022
cd /a/code/spmm
P=.venv/Scripts/python
S=scratch/2026-11-25_closest_defender/screen
SEASONS=$1
$P $S/looks.py --seasons $SEASONS --force
$P $S/screen.py build --seasons $SEASONS --force
for cut in 25 10 50; do
  $P $S/looks.py --split date --folds looks_cut$cut --seasons $SEASONS --force
  $P $S/screen.py build --date looks_cut$cut --seasons $SEASONS --force
done
echo "refresh $SEASONS done"
