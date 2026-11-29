"""Shared pieces for the whole-season solve: every field-goal attempt of a season with what the play-by-play knows
before the result, the served per-quarter counts of one date, and the exact count-conditioned placement.

Nothing here asks stats.nba.com.  Served counts are only read from data/tracking/pinning_counts/<season>/<date>/.

Inputs known before the result, used by every model of the range or of the defender:
    spot_i, ctx_i   the pipeline's shot location and how the possession reached the shot
    dist_c          the play-by-play's shot distance, coarse inside 10 ft (0-6 ft -> 3, 6-10 ft -> 8; trap 2), feet
                    beyond
    ax_c, y_c       |x| and y in feet beyond 10 ft, -1 inside (trap 2)
    three, period   shot value, period (overtime = 5)
    prev_clock      seconds left in the period at the play-by-play row BEFORE the shot (trap 1)
    margin          the shooting team's lead before the shot, capped at 25
Never the shot-type text, never the make.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARED = HERE.parent / "shared"
COUNTS = ROOT / "data" / "tracking" / "pinning_counts"
CACHE = Path(os.environ.get("SEASON_CACHE", HERE / "cache"))      # SEASON_CACHE: a fresh folder for a rerun
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path(os.environ.get("SEASON_OUT", HERE / "out"))
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))

BANDS = ["b0_2", "b2_4", "b4_6", "b6p"]
K = 5                                   # the four ranges and "no range" (2024-25 on)
EDGES = [2.0, 4.0, 6.0]
SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
CONTEXTS = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
CATS = ["overall", "three", "two", "lt6", "lt10", "gt15"]
SERVED_CATS = ["overall", "three", "lt6", "lt10", "gt15"]
DEF_COLS = {"overall": ("D_FGA", "D_FGM"), "three": ("FG3A", "FG3M"), "two": ("FG2A", "FG2M"),
            "lt6": ("FGA_LT_06", "FGM_LT_06"), "lt10": ("FGA_LT_10", "FGM_LT_10"), "gt15": ("FGA_GT_15", "FGM_GT_15")}
D = ["d1", "d2", "d3", "d4", "d5"]
O = ["o1", "o2", "o3", "o4", "o5"]
F = ["spot_i", "ctx_i", "dist_c", "ax_c", "y_c", "three", "period", "prev_clock", "margin"]
TRUTH = {2014: "shotlog_2014_full_joined.parquet", 2015: "shotlog_2015_full_joined.parquet"}


def band_index(dist):
    return np.searchsorted(EDGES, np.asarray(dist, dtype=float), side="right")


# ---------------------------------------------------------------- shots
def shots(season: int) -> pd.DataFrame:
    """Every field-goal attempt of the regular season: keys, date, quarter key, the ten on the floor, the inputs F,
    the make, and (2014, 2015) the log's truth: def_id, def_dist, log_dist, band (-1 where not logged), in_log."""
    path = CACHE / f"shots_{season}.parquet"
    floor_path = SHARED / f"floor_{season}_RS.parquet"
    if path.exists() and path.stat().st_mtime >= floor_path.stat().st_mtime:      # rebuilt when the floor table is
        return pd.read_parquet(path)
    from openrapm.data.config import load_config
    from openrapm.data.creation_counts import season_shots
    from openrapm.data.ingest import load_gamelog
    cfg = load_config()
    fl = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet")
    fl = fl.sort_values(["game_id", "period", "action_number"], kind="stable").reset_index(drop=True)
    same = (fl.game_id == fl.game_id.shift(1)) & (fl.period == fl.period.shift(1))
    fl["prev_clock"] = np.where(same, fl.clock_s.shift(1), fl.clock_s)
    # points scored on each row, cumulated before the row: the lead before the shot
    pts = np.where(fl.action_type == "Made Shot", fl.shot_value.fillna(0), 0.0)
    ft_made = (fl.action_type == "Free Throw") & ~fl.description.fillna("").str.startswith("MISS")
    pts = pts + ft_made.to_numpy()
    home_pts = np.where(fl.team_id == fl.home_id, pts, 0.0)
    away_pts = np.where(fl.team_id == fl.away_id, pts, 0.0)
    g = fl.game_id
    hb = pd.Series(home_pts).groupby(g).cumsum() - home_pts
    ab = pd.Series(away_pts).groupby(g).cumsum() - away_pts
    fl["home_lead"] = (hb - ab).to_numpy()

    att = fl[fl.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    att["made"] = (att.action_type == "Made Shot").astype(int)
    att = att.rename(columns={"person_id": "shooter", "team_id": "team", "shot_value": "value"})
    is_home = (att.team == att.home_id).to_numpy()
    home, away = att[["h1", "h2", "h3", "h4", "h5"]].to_numpy(), att[["a1", "a2", "a3", "a4", "a5"]].to_numpy()
    defense = np.sort(np.where(is_home[:, None], away, home), axis=1)
    offense = np.sort(np.where(is_home[:, None], home, away), axis=1)
    for k in range(5):
        att[f"d{k + 1}"] = defense[:, k]
        att[f"o{k + 1}"] = offense[:, k]
    att["margin"] = np.clip(np.where(is_home, att.home_lead, -att.home_lead), -25, 25)
    blocks = fl[(fl.action_type == "") & fl.description.str.contains("BLOCK", na=False)]
    blocks = blocks.drop_duplicates(["game_id", "action_number"]).set_index(["game_id", "action_number"]).person_id
    att["blocker_id"] = blocks.reindex(pd.MultiIndex.from_frame(att[["game_id", "action_number"]])).fillna(0) \
        .astype("int64").to_numpy()

    sh, _ = season_shots(season, cfg)
    att = att.merge(sh[["game_id", "action_number", "spot", "context", "assisted", "and_one"]],
                    on=["game_id", "action_number"], how="left")
    gl = load_gamelog(season, "RS", cfg)[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    gl["GAME_DATE"] = pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")
    att = att.merge(gl.rename(columns={"GAME_ID": "game_id", "GAME_DATE": "date"}), on="game_id", how="left")

    if season in TRUTH:
        log = pd.read_parquet(SHARED / TRUTH[season], columns=["game_id", "action_number", "def_id", "def_dist",
                                                               "log_dist", "shot_clock", "dribbles", "touch_time"])
        att = att.merge(log, on=["game_id", "action_number"], how="left")
    else:
        for c in ["def_id", "def_dist", "log_dist", "shot_clock", "dribbles", "touch_time"]:
            att[c] = np.nan
    att["in_log"] = att.def_id.notna() & att.def_dist.notna()
    att["band"] = np.where(att.in_log, band_index(att.def_dist.fillna(0)), -1)
    att = features(att)
    keep = ["game_id", "date", "action_number", "period", "clock_s", "prev_clock", "shooter", "team", "value", "made",
            "x", "y", "shot_dist", "spot", "context", "assisted", "and_one", "valid", "margin", "blocker_id"] + D + O + \
        ["def_id", "def_dist", "log_dist", "shot_clock", "dribbles", "touch_time", "in_log", "band"] + \
        ["spot_i", "ctx_i", "dist_c", "ax_c", "y_c", "three", "qkey"]
    att = att[keep].reset_index(drop=True)
    for c in ["shooter", "team", "value", "made"] + D + O:
        att[c] = att[c].fillna(0).astype("int64")
    att["def_id"] = att.def_id.fillna(0).astype("int64")
    att.to_parquet(path, index=False)
    return att


def foulers(season: int) -> pd.DataFrame:
    """game_id, action_number, fouler_id for made shots with a shooting foul by the defense at the same clock within
    the next 12 rows, before the next shot or turnover (the shared join's rule).  Known after the result: a check,
    never an input."""
    path = CACHE / f"foulers_{season}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    fl = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet")
    action, sub = fl.action_type.to_numpy(), fl.sub_type.astype(str).to_numpy()
    team, person = fl.team_id.to_numpy(), fl.person_id.to_numpy()
    clock, period, game = fl.clock_s.to_numpy(), fl.period.to_numpy(), fl.game_id.to_numpy()
    rows = np.where(action == "Made Shot")[0]
    out = np.zeros(len(rows), dtype="int64")
    for k, row in enumerate(rows):
        for later in range(row + 1, min(row + 13, len(fl))):
            if game[later] != game[row] or period[later] != period[row] or clock[later] != clock[row]:
                break
            if action[later] in ("Made Shot", "Missed Shot", "Turnover"):
                break
            if action[later] == "Foul" and "Shooting" in sub[later] and team[later] != team[row]:
                out[k] = person[later]
                break
    f = pd.DataFrame({"game_id": game[rows], "action_number": fl.action_number.to_numpy()[rows], "fouler_id": out})
    f = f[f.fouler_id > 0].drop_duplicates(["game_id", "action_number"])
    f.to_parquet(path, index=False)
    return f


def features(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["spot_i"] = s.spot.map({k: i for i, k in enumerate(SPOTS)}).fillna(-1).astype(int)
    s["ctx_i"] = s.context.map({k: i for i, k in enumerate(CONTEXTS)}).fillna(-1).astype(int)
    d = s.shot_dist.fillna(0).to_numpy(float)
    s["dist_c"] = np.where(d < 6, 3.0, np.where(d < 10, 8.0, np.minimum(np.round(d), 35)))
    far = d >= 10
    s["ax_c"] = np.where(far, np.round(np.abs(s.x.fillna(0)) / 10), -1.0)
    s["y_c"] = np.where(far, np.round(s.y.fillna(0) / 10), -1.0)
    s["three"] = (s.value == 3).astype(int)
    s["period"] = np.minimum(s.period.astype(int), 5)
    s["qkey"] = np.where(s.period <= 4, s.date + "|q" + s.period.astype(str), s.date + "|OT")
    return s


# ---------------------------------------------------------------- served counts
def _table(path: Path):
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    body = json.loads(saved["text"])
    sets = body.get("resultSets", body.get("resultSet"))
    if isinstance(sets, dict):
        sets = [sets]
    s = sets[0]
    return pd.DataFrame(s["rowSet"], columns=s["headers"])


def date_complete(season: int, date: str, overtime: bool, defender: bool = True) -> bool:
    d = COUNTS / str(season) / date
    need = [f"shot__{b}_q{q}" for b in BANDS for q in "1234"] + \
        ([f"defend__{c}_q{q}" for c in SERVED_CATS for q in "1234"] if defender else [])
    if overtime:
        need += [f"shot__{b}" for b in BANDS] + ([f"defend__{c}" for c in SERVED_CATS] if defender else [])
    return all((d / f"{n}.json").exists() for n in need)


def date_counts(season: int, date: str, overtime: bool, defender: bool = True):
    """As below; defender=False reads no defender answers and returns an empty defender table."""
    if not defender:
        s, _ = _date_counts(season, date, overtime, defender=False)
        return s, pd.DataFrame(columns=["qkey", "player"] + CATS)
    return _date_counts(season, date, overtime)


def _date_counts(season: int, date: str, overtime: bool, defender: bool = True):
    """The served counts of one date, per quarter and (dates with an overtime game) for overtime as the game less its
    four quarters.  Returns (shooter, defender):
        shooter  qkey, player, value (2 or 3), b0_2, b2_4, b4_6, b6p   attempts by range
        defender qkey, player, overall, three, two, lt6, lt10, gt15     attempts on which he was the closest defender
    Cached per date under cache/counts_<season>/<date>.parquet (two files)."""
    cdir = CACHE / f"counts_{season}"
    cdir.mkdir(exist_ok=True)
    ps, pd_ = cdir / f"{date}_shooter.parquet", cdir / f"{date}_defender.parquet"
    if ps.exists() and (pd_.exists() or not defender):
        return pd.read_parquet(ps), (pd.read_parquet(pd_) if defender else None)
    d = COUNTS / str(season) / date
    windows = [("1", "_q1"), ("2", "_q2"), ("3", "_q3"), ("4", "_q4")] + ([("G", "")] if overtime else [])
    srows, drows = [], []
    for w, tag in windows:
        for b in BANDS:
            t = _table(d / f"shot__{b}{tag}.json")
            if t is None or t.empty:
                continue
            for v in (2, 3):
                srows.append(pd.DataFrame({"w": w, "player": t.PLAYER_ID.astype("int64"), "value": v, "band": b,
                                           "n": t[f"FG{v}A"].astype(float)}))
        for c in (SERVED_CATS if defender else []):
            t = _table(d / f"defend__{c}{tag}.json")
            if t is None or t.empty:
                continue
            a, _ = DEF_COLS[c]
            drows.append(pd.DataFrame({"w": w, "player": t.CLOSE_DEF_PERSON_ID.astype("int64"), "cat": c,
                                       "n": t[a].astype(float)}))
    if srows:
        s = pd.concat(srows, ignore_index=True).pivot_table(index=["w", "player", "value"], columns="band",
                                                            values="n", aggfunc="sum", fill_value=0)
        s = s.reindex(columns=BANDS, fill_value=0)
        s = _overtime(s).reset_index()
        s.insert(0, "qkey", np.where(s.w == "OT", date + "|OT", date + "|q" + s.w.astype(str)))
        s = s.drop(columns="w")
        s = s[s[BANDS].sum(1) > 0]
    else:
        # The league serves no tracking counts at all for this date: every answer has no rows.  2024-03-09 is one,
        # seven games, nothing even unfiltered (asked again 2026-11-29).  Its shots stay on the prior and out of
        # every score, like the attempts in games the site lacks.  (The lead's fix, 2026-11-29.)
        s = pd.DataFrame({"qkey": pd.Series(dtype=str), "player": pd.Series(dtype="int64"),
                          "value": pd.Series(dtype="int64"), **{b: pd.Series(dtype=float) for b in BANDS}})
    s.to_parquet(ps, index=False)
    if not defender:
        return s, None
    if drows:
        de = pd.concat(drows, ignore_index=True).pivot_table(index=["w", "player"], columns="cat", values="n",
                                                             aggfunc="sum", fill_value=0)
        de = de.reindex(columns=SERVED_CATS, fill_value=0)
        de["two"] = de.overall - de.three
        de = _overtime(de).reset_index()
        de.insert(0, "qkey", np.where(de.w == "OT", date + "|OT", date + "|q" + de.w.astype(str)))
        de = de.drop(columns="w")[["qkey", "player"] + CATS]
        de = de[de[CATS].sum(1) > 0]
    else:
        de = pd.DataFrame({"qkey": pd.Series(dtype=str), "player": pd.Series(dtype="int64"),
                           **{c: pd.Series(dtype=float) for c in CATS}})
    de.to_parquet(pd_, index=False)
    return s, de


def _overtime(t: pd.DataFrame) -> pd.DataFrame:
    """Replace the whole-game rows ('G') by overtime rows: the game less the sum of its four quarters, at least 0."""
    lv = t.index.get_level_values("w")
    if "G" not in set(lv):
        return t
    game = t[lv == "G"].droplevel("w")
    quarters = t[lv != "G"].groupby(level=[n for n in t.index.names if n != "w"]).sum()
    ot = (game - quarters.reindex(game.index).fillna(0)).clip(lower=0)
    ot = ot[ot.sum(1) > 0]
    ot = pd.concat({"OT": ot}, names=["w"])
    return pd.concat([t[lv != "G"], ot])


# ---------------------------------------------------------------- placement
def _shift(Fm: np.ndarray, b: int) -> np.ndarray:
    G = np.zeros_like(Fm)
    src = [slice(None)] * Fm.ndim
    dst = [slice(None)] * Fm.ndim
    src[b] = slice(0, Fm.shape[b] - 1)
    dst[b] = slice(1, Fm.shape[b])
    G[tuple(dst)] = Fm[tuple(src)]
    return G


def exact_marginals(P: np.ndarray, counts: np.ndarray):
    """Each shot's chance of each outcome when the n shots must fill `counts` exactly, every placement weighted by
    the product of the shots' own chances P (n x k); and the log of the total weight of the consistent placements
    (the count likelihood).  The pinning agent's forward-backward sums, restricted to the outcomes with a count."""
    n = len(P)
    counts = np.asarray(counts, dtype=int)
    on = np.where(counts > 0)[0]
    out = np.zeros_like(P, dtype=float)
    if len(on) == 1:
        out[:, on[0]] = 1.0
        return out, float(np.log(np.clip(P[:, on[0]], 1e-300, None)).sum())
    Pk = P[:, on]
    ck = counts[on]
    k = len(on)
    shape = tuple(ck + 1)
    fwd = [np.zeros(shape)]
    fwd[0][(0,) * k] = 1.0
    ll = 0.0
    for i in range(n):
        Fm = sum(_shift(fwd[-1], b) * Pk[i, b] for b in range(k))
        z = Fm.sum()
        ll += np.log(max(z, 1e-300))
        fwd.append(Fm / max(z, 1e-300))
    ll += np.log(max(fwd[-1][tuple(ck)], 1e-300))
    bwd = [None] * (n + 1)
    R = np.zeros(shape)
    R[(0,) * k] = 1.0
    bwd[n] = R
    for i in range(n - 1, -1, -1):
        R = sum(_shift(bwd[i + 1], b) * Pk[i, b] for b in range(k))
        bwd[i] = R / max(R.sum(), 1e-300)
    flip = tuple(slice(None, None, -1) for _ in range(k))
    for i in range(n):
        Fm, Rf = fwd[i], bwd[i + 1][flip]
        for b in range(k):
            Rb = np.zeros(shape)
            src = [slice(None)] * k
            dst = [slice(None)] * k
            src[b] = slice(1, shape[b])
            dst[b] = slice(0, shape[b] - 1)
            Rb[tuple(dst)] = Rf[tuple(src)]
            out[i, on[b]] = Pk[i, b] * float((Fm * Rb).sum())
    tot = out.sum(1, keepdims=True)
    return out / np.where(tot > 0, tot, 1), ll


def soft_marginals(P: np.ndarray, target: np.ndarray, iters: int = 100) -> np.ndarray:
    """When the counts cannot be met exactly: weights per outcome so that the expected counts match `target` scaled
    to the number of shots (iterative proportional fitting)."""
    n = len(P)
    target = np.asarray(target, float)
    target = target / max(target.sum(), 1e-9) * n
    w = np.ones(P.shape[1])
    for _ in range(iters):
        Q = P * w
        Q /= Q.sum(1, keepdims=True)
        e = Q.sum(0)
        w *= np.where(e > 0, (target + 1e-9) / (e + 1e-9), 1)
    Q = P * w
    return Q / Q.sum(1, keepdims=True)


class Groups:
    """The placement problem of a set of shots: one group per (quarter key, shooter, shot value), with its counts
    over the five outcomes (four ranges, and "no range" = the play-by-play's attempts less the four ranges)."""

    def __init__(self, s: pd.DataFrame, served: pd.DataFrame, key: str = "qkey", cols=BANDS):
        """key: the shot column whose value matches served.qkey (a quarter key, or a date for per-game counts);
        cols: the served columns, one per range; one more outcome, "no range", takes the shortfall."""
        cols = list(cols)
        self.k = len(cols) + 1
        sv = served.set_index(["qkey", "player", "value"])[cols]
        self.items = []          # (row indices, counts over k, exact?)
        self.n_exact = self.n_soft = self.n_none = 0
        self.extra_served = 0
        for key, idx in s.groupby([key, "shooter", "value"]).indices.items():
            if key not in sv.index:
                self.items.append((idx, None, False))
                self.n_none += len(idx)
                continue
            c4 = sv.loc[key].to_numpy(float).round().astype(int)
            n = len(idx)
            if c4.sum() <= n:
                c = np.append(c4, n - c4.sum())
                self.items.append((idx, c, True))
                self.n_exact += n
            else:
                self.items.append((idx, np.append(c4, 0), False))
                self.n_soft += n
                self.extra_served += int(c4.sum() - n)
        self.n = len(s)

    def place(self, P: np.ndarray):
        """Chances of the five outcomes for every shot given the counts, and the total count log likelihood."""
        Q = P.copy()
        ll = 0.0
        for idx, c, exact in self.items:
            if c is None:
                continue
            if exact:
                Q[idx], l = exact_marginals(P[idx], c)
                ll += l
            else:
                Q[idx] = soft_marginals(P[idx], c)
        return Q, ll

    def forced(self) -> np.ndarray:
        f = np.zeros(self.n, bool)
        for idx, c, exact in self.items:
            if exact and (c > 0).sum() == 1:
                f[idx] = True
        return f

    def group_size(self) -> np.ndarray:
        g = np.zeros(self.n, int)
        for idx, c, exact in self.items:
            g[idx] = len(idx)
        return g


def pad5(P4: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    P = np.column_stack([P4, np.full(len(P4), eps)])
    return P / P.sum(1, keepdims=True)


def lgb_params(objective="multiclass", num_class=K, **kw):
    p = dict(objective=objective, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=3, verbose=-1, seed=0)
    if objective == "multiclass":
        p["num_class"] = num_class
    p.update(kw)
    return p


def clustered_se(x, games) -> float:
    g = pd.Series(np.asarray(x)).groupby(np.asarray(games)).sum()
    return float(np.sqrt(len(g)) * g.std() / len(x))
