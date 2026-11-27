"""The archived test (tests/test_movement.py at archive/research-2026-10) run on this folder's parser, plus the
free-throw case the 2026-11-26 change fixes.

    .venv/Scripts/python -m pytest scratch/2026-11-25_closest_defender/movement/test_mvparse.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvparse import ReleaseRules, running_clock, shot_rows  # noqa: E402


def _possession(n_extra=0):
    n = 6 * 25
    gc = 700.0 - np.arange(n) / 25.0
    release = 75
    ball = np.zeros((n, 3))
    for i in range(n):
        if i <= release:
            ball[i] = (70.5, 25.0, 3.0 if i < 40 else 8.0)
            if i in (10, 25):
                ball[i, 2] = 0.8
        elif i <= release + 25:
            a = (i - release) / 25.0
            ball[i] = (70.5 + a * (88.75 - 70.5), 25.0, 8.0 + 6.0 * np.sin(np.pi * a) + 2.0 * a)
        else:
            ball[i] = (85.0, 20.0, 3.0)
    pid = np.tile(np.r_[1, 2, 3, 4, 5, 11, 12, 13, 14, 15], (n, 1))
    team = np.tile(np.r_[[100] * 5, [200] * 5], (n, 1))
    xy = np.zeros((n, 10, 2))
    xy[:, :, 0], xy[:, :, 1] = np.linspace(40, 60, 10), 10.0
    xy[:, 0] = (70.0, 25.0)
    close = np.clip(8.0 - 5.0 * np.arange(n) / release, 3.0, 8.0)
    xy[:, 5, 0], xy[:, 5, 1] = 70.0 + close, 25.0
    T = dict(gameid="g", per=np.ones(n, dtype=int), gc=gc, sc=np.full(n, 14.0) - np.arange(n) / 25.0,
             ball=ball, pid=pid, team=team, xy=xy, ts=np.arange(n))
    T["running"] = running_clock(T)
    return T, release


SHOTS = pd.DataFrame(dict(action_number=[7], period=[1], clock=[697.0 - 2.6], shooter=[1], kind=["fga"]))


def test_release_defender_clock_dribbles():
    T, release = _possession()
    r = shot_rows(T, SHOTS, ReleaseRules(release_back=0), None).iloc[0]
    assert r.how == "rim"
    assert 0.0 <= T["gc"][release] - r.mv_gc <= 0.121
    assert abs(r.dist1 - 3.0) < 0.3 and r.d1 == 11
    assert abs(r.rim_dist - 18.75) < 0.6
    assert r.dribbles == 2
    assert r.touch_time > 2.5
    earlier = shot_rows(T, SHOTS, ReleaseRules(release_back=10), None).iloc[0]
    assert earlier.dist1 > r.dist1
    assert r.dist1_05 > r.dist1  # the defender was closing


def test_stopped_clock_flight_is_not_a_release():
    """A second flight with the game clock frozen (a free throw) must not be taken for the shot."""
    T, release = _possession()
    T["gc"][release + 30:] = T["gc"][release + 30]   # the clock stops after the shot
    T["running"] = running_clock(T)
    # a "free throw": ball held at 15 ft from the hoop, then flies to the rim, clock stopped
    for i in range(release + 60, release + 75):
        T["ball"][i] = (73.75, 25.0, 8.0)
        T["xy"][i, 0] = (73.5, 25.0)
    shots = SHOTS.assign(clock=[float(T["gc"][release + 30]) - 2.6])
    r = shot_rows(T, shots, ReleaseRules(release_back=0), None)
    assert len(r) == 0 or abs(r.iloc[0].mv_gc - T["gc"][release]) < 0.2
