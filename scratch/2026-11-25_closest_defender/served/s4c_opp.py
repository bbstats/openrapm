"""Stage 4c: two more tries at OppPlayerID on the video list (it is echoed but answered no plays with GameID).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s4c_opp.py [--ask]
"""
import sys

from ask import get, load
from s4_video import plays, video_params

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
SPECS = [
    # by date instead of GameID
    ("video_2027_1629029_opp_1630182_bydate", video_params(2027, 1629029, 1610612747, "", OppPlayerID=1630182,
                                                           DateFrom="11/18/2026", DateTo="11/18/2026")),
    # the defender's side: Josh Green (UTA) with Doncic as the opponent player
    ("video_2027_1630182_opp_1629029_def", video_params(2027, 1630182, 1610612762, "0022600268", OppPlayerID=1629029)),
]
for name, params in SPECS:
    body = get(name, "videodetailsasset", params) if ASK else load(name)
    ids, info = plays(body)
    print(name, info if ids is not None else str(info)[:400])
    if ids:
        print("   ", [(g, e) for g, e in ids][:40])
