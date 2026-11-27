"""Question 1: do the served counts agree with the shot log's truth?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q1_agree.py

Shooter side: per shooter-game where the log holds every one of his play-by-play attempts, the served attempts and
makes by band (twos and threes apart) against the log's defender distances cut at 2, 4 and 6 ft, under several
edge rules.  Defender side: the served closest-defender counts against the log's, which hold only the log's
shooters' shots, so served >= log is the check; and the served totals against the play-by-play.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BANDS = ["b0_2", "b2_4", "b4_6", "b6p"]


def load():
    shots = pd.read_parquet(HERE / "shots_2015.parquet")
    sh = pd.read_parquet(HERE / "served_shooter_2015.parquet")
    de = pd.read_parquet(HERE / "served_defender_2015.parquet")
    sh = sh[~sh.kind.str.contains("_q")]
    de = de[~de.cat.str.contains("_q")]
    full = sh.groupby("date").kind.nunique().pipe(lambda c: c[c == 5].index)
    dfull = de.groupby("date").cat.nunique().pipe(lambda c: c[c == 6].index)
    dates = sorted(set(full) & set(dfull))
    sh, de = sh[sh.date.isin(dates)], de[de.date.isin(dates)]
    return shots[shots.date.isin(dates)].copy(), sh, de, dates


def band_of(dist, edges, closed_right):
    e = np.asarray(edges)
    return np.searchsorted(e, dist, side="left" if closed_right else "right")


def main():
    shots, sh, de, dates = load()
    print(f"dates {len(dates)}, games {shots.game_id.nunique()}, FGA {len(shots)}, in log {shots.in_log.sum()}")

    # served totals against the play-by-play
    pbp = shots.groupby(["date", "shooter"]).agg(fga=("made", "size"), fgm=("made", "sum"),
                                                  fg3a=("value", lambda v: (v == 3).sum())).reset_index()
    tot = sh[sh.kind == "all"].rename(columns={"player": "shooter"})
    m = pbp.merge(tot, on=["date", "shooter"], how="outer").fillna(0)
    print(f"shooter-games: play-by-play {len(pbp)}, served total {len(tot)}; FGA equal {np.mean(m.fga == m.FGA):.4f},"
          f" FGM equal {np.mean(m.fgm == m.FGM):.4f}, 3PA equal {np.mean(m.fg3a == m.FG3A):.4f}")
    wide = sh[sh.kind.isin(BANDS)].pivot_table(index=["date", "player"], columns="kind",
                                                values=["FG2A", "FG2M", "FG3A", "FG3M"], fill_value=0)
    allk = tot.set_index(["date", "shooter"])[["FG2A", "FG3A", "FG2M", "FG3M"]]
    allk.index.names = ["date", "player"]
    flat = wide.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    j = allk.join(flat, how="left").fillna(0)
    for k in ["FG2A", "FG3A", "FG2M", "FG3M"]:
        s = sum(j[f"{k}_{b}"] for b in BANDS)
        print(f"  {k}: the four bands add up to the served total in {np.mean(s == j[k]):.4f} of shooter-games; "
              f"shortfall {int((j[k] - s).sum())} of {int(j[k].sum())}")

    # truth by band, shooter-games fully in the log
    cov = shots.groupby(["date", "shooter"]).in_log.agg(["sum", "size"])
    full = cov[cov["sum"] == cov["size"]].index
    lg = shots[shots.in_log].set_index(["date", "shooter"]).loc[lambda d: d.index.isin(full)].reset_index()
    print(f"shooter-games fully in the log: {len(full)} of {len(cov)} with a logged shot "
          f"{(cov['sum'] > 0).sum()}; shots {len(lg)}")
    rules = {"[0,2) [2,4) [4,6) [6,inf)": ([2, 4, 6], False), "[0,2] (2,4] (4,6] (6,inf)": ([2, 4, 6], True),
             "cut at 1.9/3.9/5.9 left": ([1.9, 3.9, 5.9], False), "cut at 2.1/4.1/6.1 left": ([2.1, 4.1, 6.1], False),
             "rounded to whole feet first": (None, None)}
    served_band = wide.copy()
    served_band.columns = [f"{a}_{b}" for a, b in served_band.columns]
    res = []
    for name, (edges, right) in rules.items():
        if edges is None:
            band = band_of(np.round(lg.def_dist.to_numpy()), [2, 4, 6], False)
        else:
            band = band_of(lg.def_dist.to_numpy(), edges, right)
        t = lg.assign(band=np.array(BANDS)[band])
        t["k"] = np.where(t.value == 3, "FG3", "FG2")
        a = t.groupby(["date", "shooter", "k", "band"]).size().rename("A")
        mm = t.groupby(["date", "shooter", "k", "band"]).made.sum().rename("M")
        tt = pd.concat([a, mm], axis=1).reset_index()
        rows = []
        for (date, shooter), g in tt.groupby(["date", "shooter"]):
            rec = {"date": date, "player": shooter}
            for _, r in g.iterrows():
                rec[f"{r.k}A_{r.band}"] = r.A
                rec[f"{r.k}M_{r.band}"] = r.M
            rows.append(rec)
        truth = pd.DataFrame(rows).set_index(["date", "player"])
        cols = [f"{k}{am}_{b}" for k in ["FG2", "FG3"] for am in "AM" for b in BANDS]
        truth = truth.reindex(columns=cols).fillna(0)
        sv = served_band.reindex(index=truth.index, columns=cols).fillna(0)
        acols = [c for c in cols if "A_" in c]
        res.append(dict(rule=name, shooter_games=len(truth),
                        attempts_vector_exact=np.mean((truth[acols].values == sv[acols].values).all(1)),
                        all_counts_exact=np.mean((truth.values == sv.values).all(1)),
                        band_cell_exact=np.mean(truth[acols].values == sv[acols].values),
                        shots_misplaced=np.abs(truth[acols].values - sv[acols].values).sum() / 2 / len(lg)))
    r = pd.DataFrame(res)
    print(r.to_string(index=False))
    r.to_csv(HERE / "q1_shooter_agreement.csv", index=False)

    # defender side
    dov = de[de.cat == "overall"]
    opp = shots.groupby(["date", "team"]).size()
    print(f"served closest-defender attempts total {int(dov.dfga.sum())}, play-by-play FGA {len(shots)}")
    lgd = shots[shots.in_log].groupby(["date", "def_id"]).agg(n=("made", "size"), mk=("made", "sum")).reset_index()
    md = lgd.merge(dov.rename(columns={"player": "def_id"}), on=["date", "def_id"], how="left").fillna(0)
    print(f"defender-games in the log {len(md)}; served >= log attempts {np.mean(md.dfga >= md.n):.4f}, "
          f"makes {np.mean(md.dfgm >= md.mk):.4f}; log share of served {md.n.sum() / md.dfga.sum():.3f}")
    # where every shot a defender faced is from a logged shooter we cannot tell; use games where the log holds every
    # FGA of one team: there the defending team's served counts must equal the log's exactly
    tg = shots.groupby(["game_id", "team"]).in_log.agg(["sum", "size"])
    whole = tg[tg["sum"] == tg["size"]].reset_index()
    print(f"team-games whose every FGA is in the log: {len(whole)}")
    # defender totals by category against the play-by-play: twos + threes = overall
    w = de.pivot_table(index=["date", "player"], columns="cat", values="dfga", fill_value=0)
    print(f"two + three = overall for {np.mean(w.two + w.three == w.overall):.4f} of defender-games")
    # per game: does each defending team's served total equal the opponent's FGA? (defender team id is his last team,
    # so match through the floor: the defender is one of d1..d5 on the shots of a game)
    long = shots.melt(id_vars=["date", "game_id", "team"], value_vars=["d1", "d2", "d3", "d4", "d5"],
                      value_name="player")[["date", "game_id", "team", "player"]].drop_duplicates()
    g = long.merge(dov, on=["date", "player"], how="left").fillna({"dfga": 0})
    g = g.groupby(["game_id", "team_x"]).dfga.sum()
    fga = shots.groupby(["game_id", "team"]).size()
    fga.index.names = ["game_id", "team_x"]
    cmp_ = pd.concat([g, fga.rename("fga")], axis=1)
    print(f"team-games where the defenders' served attempts equal the shooting team's FGA: "
          f"{np.mean(cmp_.dfga == cmp_.fga):.4f}; mean gap {np.mean(cmp_.fga - cmp_.dfga):.2f}")
    # truth: defender on the floor
    lg2 = shots[shots.in_log]
    on = (lg2[["d1", "d2", "d3", "d4", "d5"]].to_numpy() == lg2.def_id.to_numpy()[:, None]).any(1)
    print(f"logged shots whose true closest defender is one of the five on the floor: {on.mean():.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
