"""Read-only: the report's tables from read.py's csv files, the random folds and the three shares of a season.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/show.py
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
D = "A:/code/spmm/outputs/direct/looks/"
SETS = [("three quarters, random", ""), ("first tenth", "_looks_cut10"), ("first quarter", "_looks_cut25"),
        ("first half", "_looks_cut50")]
COLS = ["all", "se", "z", "better", "of", "1997-2006", "2007-2016", "2017-2026", "2014-2016", "shuffled", "passes"]

for label, suffix in SETS:
    print(f"\n===== rated from the {label} of a season")
    t = pd.read_csv(D + f"read_add_one{suffix}.csv")
    print(t[["end", "candidate", *COLS]].round(3).to_string(index=False))
    print(pd.read_csv(D + f"read_control{suffix}.csv")[["check", *COLS]].round(3).to_string(index=False))
    lists = pd.read_csv(D + f"read_lists{suffix}.csv")
    print(lists[["list", "end", *COLS]].round(3).to_string(index=False))
    steps = pd.read_csv(D + f"read_steps{suffix}.csv")
    if len(steps):
        print(steps[["stage", "step", "added", *[c for c in COLS if c in steps.columns], "against_start"]]
              .round(3).to_string(index=False))
    tiers = pd.read_csv(D + f"read_tiers{suffix}.csv")
    tiers = tiers[(tiers.reading != "whole weights, this tier only")
                  & tiers.candidate.isin(["a_loc", "c_loc", "a_surprise", "c_surprise", "b_surprise", "cb_surprise",
                                          "a_raw", "c_raw"])]
    print(tiers[["candidate", "players", *COLS]].round(3).to_string(index=False))
