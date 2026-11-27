"""2015-16 movement files -> one row per attempt and one row per game and attacker-defender pair.

The release finder (`find_release`) and the pooled timeline are the archived `src/eracoef/movement.py` of tag
archive/research-2026-10, copied unchanged (rules release_back=3, the calibrated October values).  Added here:
the five defenders' distances at the release and 0.5 s and 1.0 s before it, whether each stands between the shooter
and the rim, the passer from the tracking, and who guards whom.

Who guards whom, two rules, each frame of half-court play (all ten players in one half, clock running):
  rule B (main): an attacker's defender is the defender nearest the point 0.62 x attacker + 0.11 x ball + 0.27 x rim
     (the average guarding spot fitted by Franks, Miller, Bornn and Goldsberry 2015 on SportVU);
  rule A: the defender nearest the attacker.
Over a possession, the guarding defender is the one assigned on most of its half-court frames before the release.
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HOOPS = np.array([[5.25, 25.0], [88.75, 25.0]])
SEVEN_ZIP = r"C:\Program Files\7-Zip\7z.exe"


@dataclass
class ReleaseRules:
    window_before: float = 1.5
    window_after: float = 8.0
    expected_lag: float = 2.6
    near_ft: float = 4.0
    release_ft: float = 2.5
    release_back: int = 3
    rim_ft: float = 3.0
    rim_z: tuple = (7.0, 14.0)
    max_flight: float = 2.5
    hold_ft: float = 3.5
    hold_gap: int = 4
    bounce_ft: float = 2.5


def timeline(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    seen = {}
    roster = {}
    for e in d["events"]:
        for side in ("home", "visitor"):
            t = e.get(side) or {}
            for p in t.get("players", []):
                roster[int(p["playerid"])] = (int(t["teamid"]), p.get("position", ""), side)
        for m in e["moments"]:
            ts = m[1]
            if ts in seen:
                continue
            ents = m[5]
            if len(ents) < 11 or ents[0][0] != -1:
                continue
            seen[ts] = m
    del d["events"]
    ks = sorted(seen)
    n = len(ks)
    per = np.empty(n, dtype=np.int16)
    gc = np.empty(n)
    sc = np.empty(n)
    ball = np.empty((n, 3))
    pid = np.empty((n, 10), dtype=np.int64)
    team = np.empty((n, 10), dtype=np.int64)
    xy = np.empty((n, 10, 2))
    for i, ts in enumerate(ks):
        m = seen[ts]
        per[i], gc[i] = m[0], m[2]
        sc[i] = np.nan if m[3] is None else m[3]
        b = m[5][0]
        ball[i] = b[2], b[3], b[4]
        for k, p in enumerate(m[5][1:11]):
            team[i, k], pid[i, k], xy[i, k, 0], xy[i, k, 1] = p[0], p[1], p[2], p[3]
    return dict(gameid=d["gameid"], gamedate=d.get("gamedate"), per=per, gc=gc, sc=sc, ball=ball, pid=pid,
                team=team, xy=xy, ts=np.asarray(ks, dtype=np.int64), roster=roster)


def _nearest_hoop(xy):
    dd = np.hypot(xy[:, None, 0] - HOOPS[None, :, 0], xy[:, None, 1] - HOOPS[None, :, 1])
    return HOOPS[np.argmin(dd, axis=1)]


def running_clock(T: dict) -> np.ndarray:
    dt = np.r_[0.0, T["gc"][:-1] - T["gc"][1:]]
    same = np.r_[False, T["per"][1:] == T["per"][:-1]]
    return same & (dt > 0) & (dt <= 0.1)


def find_release(T: dict, period: int, clock: float, shooter: int, rules: ReleaseRules):
    """The archive's finder with two changes (2026-11-26): the release must fall while the game clock runs (the
    October version could take a free throw's flight, clock stopped at the same reading, for an and-one's shot), and
    when no flight reaches the rim (most blocks) the release is the last frame of the ball in the shooter's hands
    above 6.5 ft ("launch") before falling back to the archive's "last"."""
    w = np.flatnonzero((T["per"] == period) & (T["gc"] >= clock - rules.window_before)
                       & (T["gc"] <= clock + rules.window_after))
    if len(w) < 10:
        return None
    on = (T["pid"][w] == shooter)
    w = w[on.any(axis=1)]
    if len(w) < 10:
        return None
    run = T["running"][w]
    j = np.argmax(T["pid"][w] == shooter, axis=1)
    sxy = T["xy"][w, j]
    b = T["ball"][w]
    d = np.hypot(b[:, 0] - sxy[:, 0], b[:, 1] - sxy[:, 1])
    hoop = _nearest_hoop(sxy)
    hd = np.hypot(b[:, 0] - hoop[:, 0], b[:, 1] - hoop[:, 1])
    at_rim = (hd < rules.rim_ft) & (b[:, 2] > rules.rim_z[0]) & (b[:, 2] < rules.rim_z[1])
    near = np.flatnonzero((d <= rules.near_ft) & run)
    if not len(near):
        return None
    gc = T["gc"][w]
    best, best_gap = None, np.inf
    for k in np.flatnonzero(at_rim):
        before = near[near < k]
        if not len(before) or gc[before[-1]] - gc[k] > rules.max_flight:
            continue
        c = np.flatnonzero((d[:k] <= rules.release_ft) & run[:k])
        if not len(c):
            continue
        r = int(c[-1])
        gap = abs(gc[r] - (clock + rules.expected_lag))
        if gap < best_gap:
            best, best_gap = r, gap
    if best is not None:
        return w, j, max(best - rules.release_back, 0), "rim", hoop
    held = (d <= rules.release_ft) & run
    launch = np.flatnonzero(held[:-1] & ~held[1:] & (b[:-1, 2] >= 6.5) & (d[1:] > rules.release_ft))
    if len(launch):
        r = int(launch[np.argmin(np.abs(gc[launch] - (clock + rules.expected_lag)))])
        if abs(gc[r] - (clock + rules.expected_lag)) <= 3.0:
            return w, j, max(r - rules.release_back, 0), "launch", hoop
    r = int(near[np.argmin(np.abs(gc[near] - (clock + rules.expected_lag)))])
    return w, j, max(r - rules.release_back, 0), "last", hoop


def _possession(d: np.ndarray, r: int, hold_ft: float, gap: int) -> int:
    start, miss = r, 0
    for i in range(r, -1, -1):
        if d[i] <= hold_ft:
            start, miss = i, 0
        else:
            miss += 1
            if miss > gap:
                break
    return start


# ---------------------------------------------------------------- who guards whom

def _assign(att, dfn, ball, hoop):
    """att, dfn (n,5,2), ball (n,2), hoop (n,2) -> (rule A, rule B) defender column per attacker (n,5)."""
    dA = np.hypot(*(att[:, :, None, :] - dfn[:, None, :, :]).transpose(3, 0, 1, 2))
    tgt = 0.62 * att + 0.11 * ball[:, None, :] + 0.27 * hoop[:, None, :]
    dB = np.hypot(*(tgt[:, :, None, :] - dfn[:, None, :, :]).transpose(3, 0, 1, 2))
    return dA.argmin(axis=2), dB.argmin(axis=2)


def halfcourt(T: dict, attack: dict):
    """Per frame: is it half-court play with the clock running, the offense team, its five ids and xy, the five
    defenders, and the two rules' assigned defender id per attacker.  `attack[(team, period)]` = hoop index."""
    n = len(T["gc"])
    x = T["xy"][:, :, 0]
    side = np.where((x < 47).all(axis=1), 0, np.where((x > 47).all(axis=1), 1, -1))
    dt = np.r_[0.0, T["gc"][:-1] - T["gc"][1:]]
    same = np.r_[False, T["per"][1:] == T["per"][:-1]]
    running = same & (dt > 0) & (dt <= 0.1)
    teams = np.unique(T["team"])
    off = np.zeros(n, dtype=np.int64)
    for (tm, p), h in attack.items():
        m = (T["per"] == p) & (side == h)
        off[m] = tm
    is_off = T["team"] == off[:, None]
    ok = running & (side >= 0) & (off != 0) & (is_off.sum(axis=1) == 5)
    idx = np.flatnonzero(ok)
    order = np.argsort(~is_off[idx], axis=1, kind="stable")
    ocol, dcol = order[:, :5], order[:, 5:]
    rows = idx[:, None]
    att = T["xy"][rows, ocol]
    dfn = T["xy"][rows, dcol]
    hoop = HOOPS[side[idx]]
    hoop5 = np.broadcast_to(hoop, (len(idx), 2))
    aA, aB = _assign(att, dfn, T["ball"][idx, :2], hoop5)
    oid = T["pid"][rows, ocol]
    did = T["pid"][rows, dcol]
    gA = np.take_along_axis(did, aA, axis=1)
    gB = np.take_along_axis(did, aB, axis=1)
    return dict(idx=idx, ok=ok, off=off, oid=oid, gA=gA, gB=gB, dt=np.clip(dt[idx], 0, 0.1), teams=teams)


def pair_table(H: dict) -> pd.DataFrame:
    n = len(H["idx"])
    rows = []
    for rule, g in (("A", H["gA"]), ("B", H["gB"])):
        df = pd.DataFrame(dict(attacker=H["oid"].ravel(), defender=g.ravel(),
                               secs=np.repeat(H["dt"], 5), rule=rule))
        rows.append(df.groupby(["rule", "attacker", "defender"], as_index=False)["secs"].sum())
    return pd.concat(rows, ignore_index=True) if n else pd.DataFrame()


def _mode(a: np.ndarray):
    if not len(a):
        return -1, np.nan
    v, c = np.unique(a, return_counts=True)
    k = int(np.argmax(c))
    return int(v[k]), float(c[k] / len(a))


# ---------------------------------------------------------------- per attempt

def shot_rows(T: dict, shots: pd.DataFrame, rules: ReleaseRules, H: dict | None) -> pd.DataFrame:
    rules = rules or ReleaseRules()
    out = []
    pos_in_h = np.full(len(T["gc"]), -1, dtype=np.int64)
    if H is not None:
        pos_in_h[H["idx"]] = np.arange(len(H["idx"]))
    for s in shots.itertuples(index=False):
        hit = find_release(T, int(s.period), float(s.clock), int(s.shooter), rules)
        if hit is None:
            continue
        w, j, r, how, hoop = hit
        fr = int(w[r])
        sh_col = int(j[r])
        sxy = T["xy"][fr, sh_col]
        h = hoop[r]
        sh_team = T["team"][fr, sh_col]
        opp = np.flatnonzero(T["team"][fr] != sh_team)
        mates = np.flatnonzero((T["team"][fr] == sh_team))
        if len(opp) != 5 or len(mates) != 5:
            continue
        dxy = T["xy"][fr, opp]
        dd = np.hypot(*(dxy - sxy).T)
        order = np.argsort(dd)
        opp = opp[order]
        dd = dd[order]
        dids = T["pid"][fr, opp]
        # between the shooter and the rim: cosine of the angle at the shooter between the defender and the rim
        v_rim = h - sxy
        v_def = T["xy"][fr, opp] - sxy
        cosang = (v_def @ v_rim) / (np.hypot(*v_def.T) * max(np.hypot(*v_rim), 1e-6) + 1e-9)
        def_rim = np.hypot(*(T["xy"][fr, opp] - h).T)
        rec = dict(game_id=T["gameid"], action_number=int(s.action_number), kind=s.kind, how=how,
                   mv_gc=float(T["gc"][fr]), mv_lag=float(T["gc"][fr] - s.clock), mv_shot_clock=float(T["sc"][fr]),
                   rim_dist=float(np.hypot(*(sxy - h))), ball_z=float(T["ball"][fr, 2]),
                   sx=float(abs(sxy[0] - h[0])), sy=float(sxy[1] - 25.0), shooter_mv=int(T["pid"][fr, sh_col]))
        for k in range(5):
            rec[f"d{k + 1}"] = int(dids[k])
            rec[f"dist{k + 1}"] = float(dd[k])
            rec[f"cos{k + 1}"] = float(cosang[k])
            rec[f"drim{k + 1}"] = float(def_rim[k])
        # the same defenders 0.5 s and 1.0 s before the release
        for lag, tag in ((0.5, "05"), (1.0, "10")):
            cand = np.flatnonzero((T["per"] == T["per"][fr]) & (np.abs(T["gc"] - (T["gc"][fr] + lag)) < 0.06))
            ok = False
            if len(cand):
                f2 = int(cand[np.argmin(np.abs(T["gc"][cand] - (T["gc"][fr] + lag)))])
                ids2 = T["pid"][f2]
                if (ids2 == rec["shooter_mv"]).any():
                    s2 = T["xy"][f2, int(np.argmax(ids2 == rec["shooter_mv"]))]
                    ok = True
                    for k in range(5):
                        m = np.flatnonzero(ids2 == dids[k])
                        rec[f"dist{k + 1}_{tag}"] = float(np.hypot(*(T["xy"][f2, m[0]] - s2))) if len(m) else np.nan
            if not ok:
                for k in range(5):
                    rec[f"dist{k + 1}_{tag}"] = np.nan
        # touch, dribbles, the passer from the tracking
        b = T["ball"][w]
        sx = T["xy"][w, j]
        dball = np.hypot(b[:, 0] - sx[:, 0], b[:, 1] - sx[:, 1])
        st = _possession(dball, r, rules.hold_ft, rules.hold_gap)
        z = b[st:r + 1, 2]
        rec["dribbles"] = int(np.sum((z[1:-1] < z[:-2]) & (z[1:-1] <= z[2:]) & (z[1:-1] < rules.bounce_ft))) if len(z) > 2 else 0
        rec["touch_time"] = float(T["gc"][w[st]] - T["gc"][fr])
        f0 = int(w[st])
        passer, pgap = -1, np.nan
        for i in range(f0 - 1, max(f0 - 100, 0), -1):
            if T["per"][i] != T["per"][fr] or T["gc"][i] - T["gc"][f0] > 4.0:
                break
            tm = np.flatnonzero((T["team"][i] == sh_team) & (T["pid"][i] != rec["shooter_mv"]))
            if not len(tm):
                continue
            db = np.hypot(*(T["xy"][i, tm] - T["ball"][i, :2]).T)
            k = int(np.argmin(db))
            if db[k] < 3.0:
                passer, pgap = int(T["pid"][i, tm[k]]), float(T["gc"][i] - T["gc"][f0])
                break
        rec["passer_mv"], rec["passer_gap"] = passer, pgap
        # who guards whom at the release (direct) ...
        att = T["xy"][fr, mates][None]
        dfn = T["xy"][fr, opp][None]
        aA, aB = _assign(att, dfn, T["ball"][fr, :2][None], h[None])
        mids = T["pid"][fr, mates]
        shooter_slot = int(np.flatnonzero(mids == rec["shooter_mv"])[0])
        rec["guardA_rel"] = int(dids[aA[0, shooter_slot]])
        rec["guardB_rel"] = int(dids[aB[0, shooter_slot]])
        # each of the five defenders: the attacker he is assigned at the release (rule B; -1 if none)
        for k in range(5):
            hit_k = np.flatnonzero(aB[0] == k)
            rec[f"man{k + 1}_rel"] = int(mids[hit_k[0]]) if len(hit_k) == 1 else (int(mids[hit_k[np.argmin(np.hypot(*(att[0, hit_k] - dfn[0, k]).T))]]) if len(hit_k) else -1)
        # ... and over the half-court frames of the possession before the release
        set_secs, gA, gB, shA, shB = 0.0, -1, -1, np.nan, np.nan
        mans = [-1] * 5
        if H is not None:
            i = fr - 1
            hs = []
            while i >= 0 and pos_in_h[i] >= 0 and H["off"][i] == sh_team and T["per"][i] == T["per"][fr] \
                    and T["gc"][i] - T["gc"][fr] <= 24.0:
                hs.append(pos_in_h[i])
                i -= 1
            # allow the release frame itself to sit outside (a step over the line) -- the run is read backwards
            if hs:
                hs = np.asarray(hs[::-1])
                set_secs = float(H["dt"][hs].sum())
                o = H["oid"][hs]
                sel = o == rec["shooter_mv"]
                gA, shA = _mode(H["gA"][hs][sel])
                gB, shB = _mode(H["gB"][hs][sel])
                for k in range(5):
                    hit_k = H["gB"][hs] == dids[k]
                    m, _ = _mode(o[hit_k])
                    mans[k] = m
        rec.update(set_secs=set_secs, guardA_poss=gA, guardB_poss=gB, guardA_share=shA, guardB_share=shB)
        for k in range(5):
            rec[f"man{k + 1}_poss"] = mans[k]
        out.append(rec)
    return pd.DataFrame(out)


def unpack(archive: Path, tmp: Path) -> str | None:
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    subprocess.run([SEVEN_ZIP, "x", "-y", f"-o{tmp}", str(archive)], capture_output=True, check=False)
    js = glob.glob(str(tmp / "*.json"))
    return js[0] if js else None


def parse_game(js: str, shots: pd.DataFrame, rules: ReleaseRules | None = None):
    rules = rules or ReleaseRules()
    T = timeline(js)
    T["running"] = running_clock(T)
    gid = T["gameid"]
    # pass 1: the releases alone, to learn which hoop each team attacks in each period
    att = {}
    for s in shots[shots.kind == "fga"].itertuples(index=False):
        hit = find_release(T, int(s.period), float(s.clock), int(s.shooter), rules)
        if hit is None:
            continue
        w, j, r, how, hoop = hit
        if how != "rim":
            continue
        hi = int(np.argmin(np.hypot(*(HOOPS - hoop[r]).T)))
        att.setdefault((int(s.team), int(s.period)), []).append(hi)
    attack = {k: int(round(np.mean(v))) for k, v in att.items() if len(v) >= 3}
    H = halfcourt(T, attack) if attack else None
    rows = shot_rows(T, shots, rules, H)
    pairs = pair_table(H) if H is not None else pd.DataFrame()
    roster = pd.DataFrame([dict(player_id=k, team=v[0], position=v[1], side=v[2]) for k, v in T["roster"].items()])
    for d in (rows, pairs, roster):
        if len(d) and "game_id" not in d.columns:
            d.insert(0, "game_id", gid)
    hc_secs = float(H["dt"].sum()) if H is not None else 0.0
    info = dict(game_id=gid, frames=len(T["gc"]), hc_secs=hc_secs, attack_keys=len(attack))
    return gid, rows, pairs, roster, info
