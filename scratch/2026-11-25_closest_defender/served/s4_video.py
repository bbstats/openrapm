"""Stage 4: per-shot routes.  Does the video list honor the tracking filters?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s4_video.py [--ask] [--step=N]

A player-game whose band counts are already held (stage 1).  The list for ContextMeasure=FGA with no band, then
with each band.  The band filter is honored only if (a) the lists differ, (b) the four band lists are disjoint,
(c) their sizes equal the stage-1 band counts, and (d) their union is the no-band list.
"""
import json
import sys

import pandas as pd

from ask import defaults, get, load
from truth import BANDS, DATES, season_str

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
STEP = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--step=")), "99"))

CASES = {   # season: (player, team, game)  -- a player-game with every band nonzero in stage 1
    2015: (202691, 1610612744, "0021400533"),      # Klay Thompson: 4 / 6 / 11 / 4 by band, 25 FGA
    2026: (1630162, 1610612750, "0022500416"),     # Anthony Edwards: 3 / 6 / 11 / 7, 27 FGA
}


def video_params(season, player, team, game, **extra):
    p = defaults("videodetailsasset.VideoDetailsAsset", team_id=team, player_id=player, context_measure_detailed="FGA",
                 season=season_str(season), season_type_all_star="Regular Season", game_id_nullable=game)
    p.update(extra)
    return p


def plays(body):
    """(game id, event id) for each play in a video-list answer, and the answer's other keys."""
    if body is None or "_error" in body:
        return None, body
    rs = body.get("resultSets", {})
    meta = rs.get("Meta", {}) if isinstance(rs, dict) else {}
    pl = rs.get("playlist", []) if isinstance(rs, dict) else []
    return [(p.get("gi"), p.get("ei")) for p in pl], {"keys": list(body.keys()), "rs_keys": list(rs.keys()) if isinstance(rs, dict) else None, "n": len(pl)}


def main():
    out = {}
    for season, (player, team, game) in CASES.items():
        if player is None:
            continue
        steps = [("all", {})] + [(f"band_{b.split(' ')[0]}", {"CloseDefDistRange": b}) for b in BANDS]
        for i, (tag, extra) in enumerate(steps):
            if i >= STEP:
                break
            name = f"video_{season}_{player}_{tag}"
            body = get(name, "videodetailsasset", video_params(season, player, team, game, **extra)) if ASK else load(name)
            ids, info = plays(body)
            out[(season, tag)] = ids
            print(season, tag, info if ids is not None else str(info)[:300])
            if body and "parameters" in body:
                print("   echoed parameters:", body["parameters"])
    return out


if __name__ == "__main__":
    main()
