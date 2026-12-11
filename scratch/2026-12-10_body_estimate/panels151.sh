#!/usr/bin/env bash
# Experiment 151's side panels, outputs/est151/: the season panel with the estimate's lines beside it, then the
# season so far at 0.25, 0.5 and 0.75, both under config_est151_panel.yaml (last_season 2026: nothing fetched).
set -uo pipefail
cd /a/code/spmm || exit 1
export PYTHONIOENCODING=utf-8 OPENRAPM_JOBS=1
export OPENRAPM_CONFIG=A:/code/spmm/scratch/2026-12-10_body_estimate/config_est151_panel.yaml
DIR=outputs/est151
.venv/Scripts/python -u -m openrapm data panel --force > $DIR/panel.log 2>&1; echo "panel exit $?" >> $DIR/panel.log
.venv/Scripts/python -u -m openrapm data panel --so-far 0.25,0.5,0.75 --force > $DIR/panel_so_far.log 2>&1
echo "so far exit $?" >> $DIR/panel_so_far.log
