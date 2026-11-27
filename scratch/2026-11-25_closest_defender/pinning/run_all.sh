#!/usr/bin/env bash
# Reruns every result from the saved answers (no request is made): about 15 minutes.
#   bash scratch/2026-11-25_closest_defender/pinning/run_all.sh > scratch/2026-11-25_closest_defender/pinning/run_all.log 2>&1
set -e
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=3
P=scratch/2026-11-25_closest_defender/pinning
PY=.venv/Scripts/python
$PY $P/build.py served
echo "=== q1"; $PY $P/q1_agree.py; $PY $P/q1_explore.py
echo "=== period"; $PY $P/period_check.py
echo "=== q2"; $PY $P/q2_bands.py
echo "=== q3"; $PY $P/q3_defender.py
echo "=== q4"; $PY $P/q4_joint.py
echo "=== q5"; $PY $P/q5_worth.py
echo "=== quarters"; $PY $P/q7_quarters.py
echo "=== 2027"; $PY $P/check_2027.py
echo "=== q6"; $PY $P/q6_scale.py
$PY $P/se_check.py
echo "=== follow-up: per quarter on 10 dates"; $PY $P/q8_quarters.py
