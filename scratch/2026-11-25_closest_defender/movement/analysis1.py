"""Coverage, the check against the NBA's per-defender season counts, identity numbers (4a, 4c) and distance
spreads (5a, 5b).  Prints every table and saves each as tables/<name>.csv.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/analysis1.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB, frame  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
SPOTS = ["rim", "paint", "mid", "long_two", "corner_three", "above_break_three"]
CTX = ["putback", "second_chance", "transition", "early", "s7_14", "s14_20", "s20_plus"]
BANDS = [0, 2, 4, 6, np.inf]
BL = ["0-2", "2-4", "4-6", "6+"]


def show(name, df):
    print(f"\n== {name}\n{df.to_string()}")
    df.to_csv(TAB / f"{name}.csv")


def share(x):
    x = np.asarray(x, float)
    p = x.mean()
    return pd.Series(dict(n=len(x), share=round(p, 3), se=round(np.sqrt(p * (1 - p) / max(len(x), 1)), 3)))


def main():
    X = frame()
    I = pd.read_parquet(Path(__file__).resolve().parent / "inputs_2016.parquet")
    I = I[I.kind == "fga"]
    games = X.game_id.unique()
    tot = I[I.game_id.isin(games)]
    print(f"labeled {len(X)} field-goal attempts of {len(tot)} in {len(games)} parsed games "
          f"({len(X) / len(tot):.3f}); how: {X.how.value_counts(normalize=True).round(3).to_dict()}")
    print("shooter ids agree", round(X.shooter_match.mean(), 4), "; five defenders agree with the floor table",
          round((X.floor_match == 5).mean(), 4))
    X = X[X.shooter_match & (X.floor_match == 5)].copy()
    X["band"] = pd.cut(X.dist1, BANDS, labels=BL, right=False)
    print("league band shares", X.band.value_counts(normalize=True).sort_index().round(3).to_dict())

    # ---- the NBA's own per-defender season counts (STATS, 82 games) against ours (the tracked games)
    rows = []
    for f, col, sel in [("defend_overall", "D_FGA", slice(None)), ("defend_3_pointers", "FG3A", X.value == 3),
                        ("defend_2_pointers", "FG2A", X.value == 2), ("defend_less_than_6ft", "FGA_LT_06", X.rim_dist < 6)]:
        d = pd.read_parquet(f"A:/code/spmm/data/raw/dashboards/tracking/{f}/2016_RS.parquet")
        d = d.set_index("CLOSE_DEF_PERSON_ID")
        off = d[col] / d["GP"]
        ours = X[sel].groupby("d1").size()
        gp = pd.concat([X[["game_id", f"d{k}"]].rename(columns={f"d{k}": "p"}) for k in range(1, 6)]).drop_duplicates()
        gp = gp.groupby("p").size()
        ours_pg = (ours / gp).dropna()
        j = pd.concat([off.rename("official"), ours_pg.rename("ours"), gp.rename("games")], axis=1).dropna()
        j = j[j.games >= 15]
        rows.append(dict(family=f, defenders=len(j), corr=round(j.corr().loc["official", "ours"], 3),
                         ratio_median=round((j.ours / j.official).median(), 3)))
    show("check_official_per_defender", pd.DataFrame(rows))

    # ---- who guards whom
    X["hc"] = X.set_secs >= 2.0
    X["guard"] = np.where(X.hc, X.guardB_poss, X.guardB_rel)
    X["is_guard"] = X.d1 == X.guard
    X["is_guardA"] = X.d1 == np.where(X.hc, X.guardA_poss, X.guardA_rel)
    hc = X[X.hc]
    print(f"\nhalf-court set of 2 s or more before the shot: {X.hc.mean():.3f} of attempts")
    agree = pd.DataFrame({
        "shooter's guard, rule A = rule B (possession)": share(hc.guardA_poss == hc.guardB_poss),
        "rule B possession = rule B at release": share(hc.guardB_poss == hc.guardB_rel),
        "closest = guard, rule B (possession)": share(hc.d1 == hc.guardB_poss),
        "closest = guard, rule A (possession)": share(hc.d1 == hc.guardA_poss),
        "closest = guard, rule B at release": share(X.d1 == X.guardB_rel),
    }).T
    show("rule_agreement", agree)
    X["blocked"] = X.blocker.notna()
    t = []
    for col, levels in (("spot", SPOTS), ("context", CTX)):
        for lv in levels:
            s = X[X[col] == lv]
            for res, ss in (("all", s), ("make", s[s.made == 1]), ("miss", s[s.made == 0])):
                r = share(ss.is_guard)
                t.append(dict(split=col, level=lv, result=res, n=int(r.n), closest_is_guard=r.share, se=r.se,
                              ruleA=round(ss.is_guardA.mean(), 3)))
    for nm, s in (("blocked", X[X.blocked]), ("and_one", X[X.and_one == 1]), ("assisted make", X[(X.made == 1) & (X.assisted == 1)]),
                  ("unassisted make", X[(X.made == 1) & (X.assisted == 0)]), ("ALL", X)):
        r = share(s.is_guard)
        t.append(dict(split="result", level=nm, result="", n=int(r.n), closest_is_guard=r.share, se=r.se,
                      ruleA=round(s.is_guardA.mean(), 3)))
    show("closest_is_guard", pd.DataFrame(t).set_index(["split", "level", "result"]))

    # when the closest defender is not the guard: who is he
    o = X[~X.is_guard & X.hc].copy()
    hg = o.guard.map(dict(zip(pd.concat([X[f"d{k}"] for k in range(1, 6)]), pd.concat([X[f"h{k}_def"] for k in range(1, 6)]))))
    o["guard_h"] = hg
    o["cat"] = np.select([(o.passer_mv > 0) & (o.man1_poss == o.passer_mv),
                          o.h1_def >= o.guard_h + 2],
                         ["the passer's defender", "a taller teammate (2 in or more)"], "another helper")
    o["guard_rank"] = np.select([o.d2 == o.guard, o.d3 == o.guard], ["2nd", "3rd"], "4th-5th")
    o["sw"] = o.d1 == o.guardB_rel
    o["guard_dist"] = np.select([o.guard == o[f"d{k}"] for k in range(2, 6)], [o[f"dist{k}"] for k in range(2, 6)], np.nan)
    o["passer_known"] = o.passer_mv > 0
    w = []
    for sp in SPOTS + ["ALL"]:
        s = o if sp == "ALL" else o[o.spot == sp]
        vc = s.cat.value_counts(normalize=True)
        w.append(dict(spot=sp, n=len(s), passer_def=round(vc.get("the passer's defender", 0), 3),
                      taller=round(vc.get("a taller teammate (2 in or more)", 0), 3),
                      other=round(vc.get("another helper", 0), 3),
                      passer_seen=round(s.passer_known.mean(), 3),
                      guard_2nd_closest=round((s.guard_rank == "2nd").mean(), 3),
                      closest_assigned_at_release=round(s.sw.mean(), 3),
                      closest_ft_median=round(s.dist1.median(), 2), guard_ft_median=round(s.guard_dist.median(), 2)))
    show("closest_not_guard_who", pd.DataFrame(w).set_index("spot"))
    print("near ties: second closest within 1 ft of the closest", round(((X.dist2 - X.dist1) < 1).mean(), 3),
          "; within 2 ft", round(((X.dist2 - X.dist1) < 2).mean(), 3))

    # ---- 4c the owner's two certain cases
    c = []
    b = X[X.blocked]
    rank = np.select([b.blocker == b[f"d{k}"] for k in range(1, 6)], [1, 2, 3, 4, 5], 0)
    for nm, s, who, rk in (("blocked shot: blocker", b, b.blocker, rank),):
        c.append(dict(case=nm, n=len(s), closest=round((rk == 1).mean(), 3), second=round((rk == 2).mean(), 3),
                      third_plus=round((rk >= 3).mean(), 3), not_on_floor=round((rk == 0).mean(), 3),
                      is_guard=round((who == s.guard).mean(), 3)))
    a = X[(X.and_one == 1) & X.fouler.notna()]
    rk = np.select([a.fouler == a[f"d{k}"] for k in range(1, 6)], [1, 2, 3, 4, 5], 0)
    c.append(dict(case="made shot with a shooting foul: fouler", n=len(a), closest=round((rk == 1).mean(), 3),
                  second=round((rk == 2).mean(), 3), third_plus=round((rk >= 3).mean(), 3),
                  not_on_floor=round((rk == 0).mean(), 3), is_guard=round((a.fouler == a.guard).mean(), 3)))
    T = frame(fga_only=False)
    T = T[(T.kind == "trip") & T.shooter_match & (T.floor_match == 5) & (T.how == "rim")]
    rk = np.select([T.fouler == T[f"d{k}"] for k in range(1, 6)], [1, 2, 3, 4, 5], 0)
    guardT = np.where(T.set_secs >= 2, T.guardB_poss, T.guardB_rel)
    c.append(dict(case="shooting-foul trip, no field goal, ball reached the rim: fouler", n=len(T),
                  closest=round((rk == 1).mean(), 3), second=round((rk == 2).mean(), 3),
                  third_plus=round((rk >= 3).mean(), 3), not_on_floor=round((rk == 0).mean(), 3),
                  is_guard=round((T.fouler == guardT).mean(), 3)))
    show("certain_cases", pd.DataFrame(c).set_index("case"))
    bb = []
    for sp in SPOTS:
        s = b[b.spot == sp]
        r = (s.blocker == s.d1)
        a2 = a[a.spot == sp]
        bb.append(dict(spot=sp, blocked_n=len(s), blocker_closest=round(r.mean(), 3) if len(s) else np.nan,
                       andone_n=len(a2), fouler_closest=round((a2.fouler == a2.d1).mean(), 3) if len(a2) else np.nan))
    show("certain_cases_by_spot", pd.DataFrame(bb).set_index("spot"))
    bd = np.select([b.blocker == b[f"d{k}"] for k in range(1, 6)], [b[f"dist{k}"] for k in range(1, 6)], np.nan)
    bd05 = np.select([b.blocker == b[f"d{k}"] for k in range(1, 6)], [b[f"dist{k}_05"] for k in range(1, 6)], np.nan)
    hw = b.assign(bd=bd, bd05=bd05, cl=(b.blocker == b.d1)).groupby("how").agg(
        n=("cl", "size"), blocker_closest=("cl", "mean"), blocker_ft=("bd", "median"), blocker_ft_05s_before=("bd05", "median"),
        closest_ft=("dist1", "median"))
    show("blocks_by_release_kind", hw.round(3))
    print("all attempts by release kind", X.how.value_counts(normalize=True).round(4).to_dict())

    # ---- 5a distance spreads
    def dstats(s):
        d = s.dist1
        bs = pd.cut(d, BANDS, labels=BL, right=False).value_counts(normalize=True).reindex(BL).fillna(0)
        return pd.Series(dict(n=len(d), mean=d.mean(), se=d.std() / np.sqrt(max(len(d), 1)), sd=d.std(),
                              p10=d.quantile(.1), p50=d.median(), p90=d.quantile(.9),
                              **{f"b{k}": v for k, v in bs.items()})).round(3)
    rows = []
    for col, levels in (("spot", SPOTS), ("context", CTX)):
        for lv in levels:
            s = X[X[col] == lv]
            for who, ss in (("all", s), ("guard", s[s.is_guard]), ("helper", s[~s.is_guard])):
                rows.append(pd.Series(dict(split=col, level=lv, closest=who)).append(dstats(ss)) if hasattr(pd.Series, "append") else pd.concat([pd.Series(dict(split=col, level=lv, closest=who)), dstats(ss)]))
    show("distance_spread", pd.DataFrame(rows).set_index(["split", "level", "closest"]))
    sc = X.groupby(["spot", "context"]).apply(lambda s: dstats(s)[["n", "mean", "sd", "b0-2", "b6+"]]).unstack("context")
    sc.to_csv(TAB / "distance_spot_by_context.csv")

    # ---- 5b known after the result
    rows = []
    for sp in SPOTS + ["ALL"]:
        s = X if sp == "ALL" else X[X.spot == sp]
        mk, ms = s[s.made == 1], s[s.made == 0]
        r = dict(spot=sp, make_n=len(mk), make_mean=mk.dist1.mean(), miss_n=len(ms), miss_mean=ms.dist1.mean(),
                 make_minus_miss=mk.dist1.mean() - ms.dist1.mean(),
                 se=np.sqrt(mk.dist1.var() / len(mk) + ms.dist1.var() / len(ms)),
                 make_b02=(mk.dist1 < 2).mean(), miss_b02=(ms.dist1 < 2).mean(),
                 make_b6=(mk.dist1 >= 6).mean(), miss_b6=(ms.dist1 >= 6).mean())
        bl, nb = ms[ms.blocked], ms[~ms.blocked]
        r.update(blocked_n=len(bl), blocked_mean=bl.dist1.mean(), unblocked_miss_mean=nb.dist1.mean())
        a1, na = mk[mk.and_one == 1], mk[mk.and_one == 0]
        r.update(andone_n=len(a1), andone_mean=a1.dist1.mean(), plain_make_mean=na.dist1.mean())
        asd, un = mk[mk.assisted == 1], mk[mk.assisted == 0]
        r.update(assisted_n=len(asd), assisted_mean=asd.dist1.mean(), unassisted_n=len(un), unassisted_mean=un.dist1.mean())
        rows.append(r)
    show("distance_after_result", pd.DataFrame(rows).set_index("spot").round(3))
    X.to_parquet(TAB / "shots_clean.parquet", index=False)


if __name__ == "__main__":
    main()
