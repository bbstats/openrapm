"""Stage 4b: more video-list tests (positive control, ContextFilter, OppPlayerID, the older videodetails, videoevents).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s4b_video_more.py [--ask]
"""
import sys

from ask import defaults, get, load
from s4_video import plays, video_params

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
B0 = "0-2 Feet - Very Tight"
KLAY = (2015, 202691, 1610612744, "0021400533")
ANT = (2026, 1630162, 1610612750, "0022500416")
LUKA = (2027, 1629029, 1610612747, "0022600268")

SPECS = [
    ("video_2015_202691_period1", "videodetailsasset", video_params(*KLAY, Period=1)),
    ("video_2015_202691_cf_band0", "videodetailsasset",
     video_params(*KLAY, ContextFilter=f"CLOSE_DEF_DIST_RANGE='{B0}'")),
    ("video_2026_1630162_all", "videodetailsasset", video_params(*ANT)),
    ("video_2026_1630162_band_0-2", "videodetailsasset", video_params(*ANT, CloseDefDistRange=B0)),
    ("video_2027_1629029_all", "videodetailsasset", video_params(*LUKA)),
    ("video_2027_1629029_opp_1630182", "videodetailsasset", video_params(*LUKA, OppPlayerID=1630182)),
    ("video_2027_1629029_opp_1629006", "videodetailsasset", video_params(*LUKA, OppPlayerID=1629006)),
    ("video_2015_202691_opp_203524", "videodetailsasset", video_params(*KLAY, OppPlayerID=203524)),  # Solomon Hill, IND
    ("videodetails_2015_202691_band_0-2", "videodetails",
     {**defaults("videodetails.VideoDetails", team_id=KLAY[2], player_id=KLAY[1], context_measure_detailed="FGA",
                 season="2014-15", season_type_all_star="Regular Season", game_id_nullable=KLAY[3]),
      "CloseDefDistRange": B0}),
    ("videoevents_2015_0021400533_14", "videoevents", {"GameID": "0021400533", "GameEventID": 14}),
]


def main():
    for name, endpoint, params in SPECS:
        body = get(name, endpoint, params) if ASK else load(name)
        ids, info = plays(body)
        print(name, info if ids is not None else str(info)[:400])
        if ids:
            print("   events:", [e for _, e in ids])
        if body and "parameters" in body:
            known = body["parameters"]
            print("   echoed:", {k: v for k, v in (known.items() if isinstance(known, dict) else []) if v not in (None, "", 0)})


if __name__ == "__main__":
    main()
