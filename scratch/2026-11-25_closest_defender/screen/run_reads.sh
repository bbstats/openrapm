# Every read: the random folds, then the season so far at a tenth, a quarter and a half.
#   bash scratch/2026-11-25_closest_defender/screen/run_reads.sh 2014,2015,...
cd /a/code/spmm
P=.venv/Scripts/python
S=scratch/2026-11-25_closest_defender/screen
B=$1
$P $S/read.py --b-seasons $B > outputs/direct/looks/logs/read.log 2>&1
for cut in 10 25 50; do
  $P $S/read.py --date looks_cut$cut --b-seasons $B > outputs/direct/looks/logs/read_cut$cut.log 2>&1
done
echo "reads done"
