"""Shared loaders for the shotlog agent: the joined 2014-15 shot log, player bio and positions, box-score season rates
with the scored game left out, defender-shooter pair events from the play-by-play, and the long table (one row per
shot and defender on the floor) the proxy models read.

Everything built here from the play-by-play and the box score exists for every season since 1997.  The shot log's own
tracking fields (def_id, def_dist, shot_clock, dribbles, touch_time) are only labels or marked as tracking.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path("A:/code/spmm")
SHARED = ROOT / "scratch/2026-11-25_closest_defender/shared"
HERE = ROOT / "scratch/2026-11-25_closest_defender/shotlog"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
D = ["d1", "d2", "d3", "d4", "d5"]
O = ["o1", "o2", "o3", "o4", "o5"]
SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
CONTEXTS = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
POS = {"G": 1, "F": 2, "C": 3}


def band(dist):
    return pd.cut(dist, [-1, 2, 4, 6, 1e9], right=False, labels=["0-2", "2-4", "4-6", "6+"])


@lru_cache(None)
def floor() -> pd.DataFrame:
    return pd.read_parquet(SHARED / "floor_2015_RS.parquet")


@lru_cache(None)
def joined() -> pd.DataFrame:
    """The joined log, with: prev_clock (the clock of the play-by-play row before the shot, trap 1), game_no (the
    game's order in the season, for odd/even splits), ok (both fives known and the true defender among them)."""
    j = pd.read_parquet(SHARED / "shotlog_2015_joined.parquet")
    f = floor()
    f = f.sort_values(["game_id", "action_number"]).reset_index(drop=True)
    prev = f.groupby("game_id").clock_s.shift(1)
    key = f[["game_id", "action_number"]].assign(prev_clock=prev.values)
    key = key[f.action_type.isin(["Made Shot", "Missed Shot"]).values].drop_duplicates(["game_id", "action_number"])
    j = j.merge(key, on=["game_id", "action_number"], how="left")
    j["prev_clock"] = j.prev_clock.fillna(j.clock_s)
    for c in O + D + ["shooter_team", "action_number", "period", "made", "value"]:
        j[c] = j[c].fillna(0).astype("int64")
    games = sorted(j.game_id.unique())
    j["game_no"] = j.game_id.map({g: i for i, g in enumerate(games)})
    j["ok"] = j.valid & j.def_on_floor & (j.def_id > 0)
    j["band"] = band(j.def_dist)
    j["spot"] = j.spot.fillna("mid")
    j["context"] = j.context.fillna("s7_14")
    return j


@lru_cache(None)
def box_lines() -> pd.DataFrame:
    """Every 2014-15 box-score line: minutes, blocks, fouls, defensive rebounds, steals, position (starters only)."""
    parts = []
    for p in sorted((ROOT / "data/raw/box/2015").glob("*.parquet")):
        b = pd.read_parquet(p, columns=["gameId", "personId", "position", "minutes", "blocks", "foulsPersonal",
                                        "reboundsDefensive", "steals"])
        parts.append(b)
    b = pd.concat(parts, ignore_index=True)
    mins = b.minutes.fillna("").astype(str)
    mm = mins.str.partition(":")
    b["min"] = pd.to_numeric(mm[0], errors="coerce").fillna(0) + pd.to_numeric(mm[2], errors="coerce").fillna(0) / 60
    b = b.rename(columns={"gameId": "game_id", "personId": "pid", "foulsPersonal": "pf", "reboundsDefensive": "dreb",
                          "blocks": "blk", "steals": "stl"})
    b["pid"] = b.pid.astype("int64")
    return b[b["min"] > 0]


@lru_cache(None)
def bio() -> pd.DataFrame:
    """player_id, height (in), weight (lb), pos (1 guard, 2 forward, 3 center): the most common box-score position over
    his starts; a player who never started takes the position whose starters' median height is nearest his."""
    from openrapm.data.bio import player_bio
    from openrapm.data.config import load_config
    b = player_bio(load_config())[["player_id", "height", "weight"]].copy()
    lines = box_lines()
    st = lines[lines.position.isin(list(POS))]
    mode = st.groupby("pid").position.agg(lambda s: s.value_counts().index[0]).map(POS)
    b["pos"] = b.player_id.map(mode)
    b["height"] = b.height.fillna(b.height.median())
    b["weight"] = b.weight.fillna(b.weight.median())
    med = b.dropna(subset=["pos"]).groupby("pos").height.median()
    nearest = b.height.apply(lambda h: (med - h).abs().idxmin())
    b["pos_from_height"] = b.pos.isna()
    b["pos"] = b.pos.fillna(nearest).astype(int)
    return b.set_index("player_id")


@lru_cache(None)
def rates_leave_game_out() -> pd.DataFrame:
    """Per player and game: his season per-36 blocks, fouls, defensive rebounds, steals and his season minutes, all
    from the box score with that game's own line taken out."""
    b = box_lines()
    tot = b.groupby("pid")[["min", "blk", "pf", "dreb", "stl"]].sum()
    g = b.set_index(["game_id", "pid"])[["min", "blk", "pf", "dreb", "stl"]]
    rest = tot.reindex(g.index.get_level_values("pid")).to_numpy() - g.to_numpy()
    r = pd.DataFrame(rest, index=g.index, columns=["min", "blk", "pf", "dreb", "stl"])
    m = r["min"].clip(lower=1)
    out = pd.DataFrame({"season_min": r["min"]}, index=g.index)
    for c in ["blk", "pf", "dreb", "stl"]:
        out[f"{c}36"] = 36 * r[c] / m
    return out


@lru_cache(None)
def pair_events() -> pd.DataFrame:
    """Defender-shooter events from the play-by-play, per game: blocks (the blocker on the shooter), shooting fouls
    (the fouler on the player who then shoots the free throws or makes the shot), steals (the stealer on the player
    charged with the turnover).  Columns game_id, d, s, kind."""
    f = floor().sort_values(["game_id", "action_number", "action_id"]).reset_index(drop=True)
    blank = f.action_type == ""
    rows = []
    # blocks and steals share action_number with the miss / the turnover
    for word, kind, partner in [("BLOCK", "blk", ["Missed Shot"]), ("STEAL", "stl", ["Turnover"])]:
        ev = f[blank & f.description.str.contains(word)][["game_id", "action_number", "person_id"]]
        pa = f[f.action_type.isin(partner)][["game_id", "action_number", "person_id"]].drop_duplicates(
            ["game_id", "action_number"])
        m = ev.merge(pa, on=["game_id", "action_number"], suffixes=("_d", "_s"))
        rows.append(pd.DataFrame({"game_id": m.game_id, "d": m.person_id_d, "s": m.person_id_s, "kind": kind}))
    # shooting fouls: the next free throw or made shot at the same clock by the other team
    action = f.action_type.to_numpy()
    sub = f.sub_type.to_numpy()
    team = f.team_id.to_numpy()
    person = f.person_id.to_numpy()
    clock = f.clock_s.to_numpy()
    game = f.game_id.to_numpy()
    idx = np.where((action == "Foul") & pd.Series(sub).str.contains("Shooting").to_numpy())[0]
    out_d, out_s, out_g = [], [], []
    for i in idx:
        for k in list(range(i - 3, i)) + list(range(i + 1, min(i + 10, len(f)))):
            if k < 0 or game[k] != game[i] or clock[k] != clock[i]:
                continue
            if action[k] in ("Free Throw",) and team[k] != team[i] and k > i:
                out_d.append(person[i]); out_s.append(person[k]); out_g.append(game[i]); break
            if action[k] == "Made Shot" and team[k] != team[i] and k < i:
                out_d.append(person[i]); out_s.append(person[k]); out_g.append(game[i]); break
    rows.append(pd.DataFrame({"game_id": out_g, "d": out_d, "s": out_s, "kind": "sfoul"}))
    ev = pd.concat(rows, ignore_index=True)
    ev["d"] = ev.d.astype("int64")
    ev["s"] = ev.s.astype("int64")
    return ev


@lru_cache(None)
def cocourt_fga() -> pd.DataFrame:
    """Per game, shooter and defender: the shooter's field-goal attempts (all of the play-by-play, not only the log's)
    with that defender on the floor."""
    f = floor()
    a = f[f.action_type.isin(["Made Shot", "Missed Shot"]) & f.valid].copy()
    home = a.team_id.to_numpy() == a.home_id.to_numpy()
    H = a[["h1", "h2", "h3", "h4", "h5"]].to_numpy()
    A = a[["a1", "a2", "a3", "a4", "a5"]].to_numpy()
    dfn = np.where(home[:, None], A, H)
    parts = []
    for k in range(5):
        parts.append(pd.DataFrame({"game_id": a.game_id.to_numpy(), "s": a.person_id.to_numpy(), "d": dfn[:, k]}))
    c = pd.concat(parts).groupby(["game_id", "s", "d"]).size().rename("n").reset_index()
    return c


def pair_features_lgo(long: pd.DataFrame) -> pd.DataFrame:
    """For each (shot, defender) row of `long`: season counts of the pair's blocks, shooting fouls and steals, and the
    shooter's attempts with the defender on the floor, all with the shot's own game left out."""
    ev = pair_events()
    cnt = ev.groupby(["game_id", "d", "s", "kind"]).size().unstack("kind", fill_value=0).reset_index()
    cc = cocourt_fga()
    per_game = cc.merge(cnt, on=["game_id", "s", "d"], how="outer").fillna(0)
    cols = ["n", "blk", "sfoul", "stl"]
    tot = per_game.groupby(["s", "d"])[cols].sum()
    pg = per_game.set_index(["game_id", "s", "d"])[cols]
    key_tot = pd.MultiIndex.from_arrays([long.shooter.to_numpy(), long.cand.to_numpy()])
    key_g = pd.MultiIndex.from_arrays([long.game_id.to_numpy(), long.shooter.to_numpy(), long.cand.to_numpy()])
    t = tot.reindex(key_tot).fillna(0).to_numpy() - pg.reindex(key_g).fillna(0).to_numpy()
    return pd.DataFrame(t, columns=["pair_" + c for c in cols], index=long.index)


def long_table(j: pd.DataFrame) -> pd.DataFrame:
    """One row per shot (rows of `j` with ok) and each of the five defenders on the floor.  Pre-result features only;
    after-result columns (is_blocker, is_fouler) kept apart.  Column y = this defender is the true closest one."""
    j = j[j.ok].reset_index(drop=True)
    j = j.assign(shot=np.arange(len(j)))
    b = bio()
    n = len(j)
    cand = j[D].to_numpy().ravel()
    rep = np.repeat(np.arange(n), 5)
    L = pd.DataFrame({"shot": rep, "cand": cand})
    base = ["game_id", "game_no", "shooter", "made", "value", "x", "y", "shot_dist", "spot", "context", "assisted",
            "and_one", "def_id", "def_dist", "blocker_id", "fouler_id", "period", "prev_clock"]
    for c in base:
        L[c] = j[c].to_numpy()[rep]
    L["y_true"] = (L.cand == L.def_id).astype(int)
    h, w, p = b.height, b.weight, b.pos
    L["s_h"] = L.shooter.map(h).fillna(78).to_numpy()
    L["s_w"] = L.shooter.map(w).fillna(215).to_numpy()
    L["s_pos"] = L.shooter.map(p).fillna(2).to_numpy()
    L["d_h"] = L.cand.map(h).fillna(78).to_numpy()
    L["d_w"] = L.cand.map(w).fillna(215).to_numpy()
    L["d_pos"] = L.cand.map(p).fillna(2).to_numpy()
    L["dh_diff"] = L.d_h - L.s_h
    L["dh_abs"] = L.dh_diff.abs()
    L["dw_diff"] = L.d_w - L.s_w
    L["same_pos"] = (L.d_pos == L.s_pos).astype(int)
    L["pos_gap"] = (L.d_pos - L.s_pos)
    # the defender's rank by height among the five, and the shooter's rank among his five
    dh = L.d_h.to_numpy().reshape(n, 5)
    L["d_hrank"] = (dh.argsort(1).argsort(1)).ravel()  # 0 shortest
    L["d_h_vs5"] = (dh - dh.mean(1, keepdims=True)).ravel()
    oh = np.stack([j[c].map(h).fillna(78).to_numpy() for c in O], 1)
    s_rank = np.array([(oh[i] < L.s_h.to_numpy()[i * 5]).sum() for i in range(n)])
    L["s_hrank"] = np.repeat(s_rank, 5)
    L["rank_gap"] = L.d_hrank - L.s_hrank
    L["rank_abs"] = L.rank_gap.abs()
    # the defender nearest the shooter in height (ties to all), and same position
    best = np.abs(dh - L.s_h.to_numpy().reshape(n, 5))
    L["is_nearest_h"] = (best == best.min(1, keepdims=True)).astype(int).ravel()
    # box-score season rates, the game left out
    r = rates_leave_game_out()
    key = pd.MultiIndex.from_arrays([L.game_id.to_numpy(), L.cand.to_numpy()])
    rr = r.reindex(key)
    for c in r.columns:
        L["d_" + c] = rr[c].fillna(0).to_numpy()
    # rates relative to the five
    for c in ["blk36", "pf36", "dreb36", "stl36", "season_min"]:
        v = L["d_" + c].to_numpy().reshape(n, 5)
        L["d_" + c + "_share5"] = (v / np.clip(v.sum(1, keepdims=True), 1e-6, None)).ravel()
    pf = pair_features_lgo(L)
    for c in pf.columns:
        L[c] = pf[c].to_numpy()
    nn = L.pair_n.clip(lower=1)
    for c in ["blk", "sfoul", "stl"]:
        L[f"pair_{c}_rate"] = L[f"pair_{c}"] / nn
        v = L[f"pair_{c}"].to_numpy().reshape(n, 5)
        L[f"pair_{c}_share5"] = (v / np.clip(v.sum(1, keepdims=True), 1e-6, None)).ravel()
    L["spot_i"] = L.spot.map({s: i for i, s in enumerate(SPOTS)}).fillna(2).astype(int)
    L["ctx_i"] = L.context.map({s: i for i, s in enumerate(CONTEXTS)}).fillna(4).astype(int)
    # after the result
    L["is_blocker"] = (L.cand == L.blocker_id).astype(int)
    L["is_fouler"] = (L.cand == L.fouler_id).astype(int)
    L["has_block"] = (L.blocker_id > 0).astype(int)
    L["has_foul"] = (L.fouler_id > 0).astype(int)
    return L


def tracking_season_features(L: pd.DataFrame) -> pd.DataFrame:
    """Each candidate's 2014-15 season totals from the NBA's tracking dashboards (whole season, so they include the
    scored game): closest-defender shots per 36 overall, twos, threes, inside 6 ft; rim shots defended per 36; and the
    share of the five for each."""
    R = ROOT / "data/raw/dashboards/tracking"
    o = pd.read_parquet(R / "defend_overall/2015_RS.parquet").groupby("CLOSE_DEF_PERSON_ID").D_FGA.sum()
    t2 = pd.read_parquet(R / "defend_2_pointers/2015_RS.parquet").groupby("CLOSE_DEF_PERSON_ID").FG2A.sum()
    t3 = pd.read_parquet(R / "defend_3_pointers/2015_RS.parquet").groupby("CLOSE_DEF_PERSON_ID").FG3A.sum()
    t6 = pd.read_parquet(R / "defend_less_than_6ft/2015_RS.parquet").groupby("CLOSE_DEF_PERSON_ID").FGA_LT_06.sum()
    pt = pd.read_parquet(R / "pt_defense/2015_RS.parquet").groupby("PLAYER_ID").agg(m=("MIN", "sum"),
                                                                                 rim=("DEF_RIM_FGA", "sum"))
    mins = box_lines().groupby("pid")["min"].sum()
    n = len(L) // 5
    out = pd.DataFrame(index=L.index)
    for name, s in [("trk_all", o), ("trk_2", t2), ("trk_3", t3), ("trk_lt6", t6), ("trk_rim", pt.rim)]:
        v = L.cand.map(s).fillna(0) * 36 / L.cand.map(mins).clip(lower=10).fillna(10)
        out[name + "36"] = v.to_numpy()
        a = v.to_numpy().reshape(n, 5)
        out[name + "_share5"] = (a / np.clip(a.sum(1, keepdims=True), 1e-6, None)).ravel()
    return out


def group_folds(games: pd.Series, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per row, assigned by game at random (the same for every script)."""
    u = np.array(sorted(games.unique()))
    rng = np.random.default_rng(seed)
    f = rng.permutation(len(u)) % k
    return pd.Series(games).map(dict(zip(u, f))).to_numpy()
