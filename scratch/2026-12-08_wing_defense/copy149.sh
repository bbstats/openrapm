#!/usr/bin/env bash
# Experiment 149's tables into the published ones, under the morning job's lock (the owner, 2026-12-09, through the
# question tool: "Adopt and publish (Recommended)").  copy149.py does the work: each published file keeps its rows of
# the seasons through 2016-17 and takes the full build's of 2017-18 on, the files before kept as *_before_wing149*.
# After scratch/2026-11-19_box_adj_reads/copy143.sh.
#     bash scratch/2026-12-08_wing_defense/copy149.sh
set -euo pipefail
cd /a/code/spmm
. scripts/daily_lock.sh
take_lock "experiment 149's tables joined into the published ones" || exit 1
trap release_lock EXIT
export OPENRAPM_WRITE_PUBLISHED=1 PYTHONIOENCODING=utf-8
.venv/Scripts/python scratch/2026-12-08_wing_defense/copy149.py write
.venv/Scripts/python scratch/2026-12-08_wing_defense/copy149.py verify
