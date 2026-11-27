"""Question 3: closest defender against matchup defender, per defender-game (13 dates of 2026-27) and per
defender-season (2018-2026).

    charged    the shots charged to him in the matchup table (attempts by the players he was matched on)
    closest    the shots on which he was the closest defender (LeagueDashPtDefend, Overall / 2s / 3s / under 6 ft)
    contested  his contested shots from the hustle box score
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import DL, OUT, R, bio, box, hustle, pairs  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
BAD = {"0022600036", "0022600152", "0022600171"}
DATES = sorted({p.name.split("__")[0] for p in (DL / "defend_date").glob("*.parquet")})
rng = np.random.default_rng(0)


def mins(s):
    try:
        a, b = str(s).split(":")
        return float(a) + float(b) / 60
    except ValueError:
        return 0.0


def hband(h):
    return pd.cut(h, [0, 75.5, 78.5, 81.5, 100], labels=["6-3 or less", "6-4 to 6-6", "6-7 to 6-9", "6-10 up"])


def pos3(p):
    p = str(p)
    return {"G": "G", "G-F": "G", "F-G": "F", "F": "F", "F-C": "F/C", "C-F": "F/C", "C": "C"}.get(p, "?")


def corr_boot(df, a, b, by="game_id", n=300):
    r0 = df[[a, b]].corr().iloc[0, 1]
    keys = df[by].unique()
    groups = {k: g.index.to_numpy() for k, g in df.groupby(by)}
    rs = []
    for _ in range(n):
        pick = rng.choice(keys, len(keys))
        idx = np.concatenate([groups[k] for k in pick])
        rs.append(df.loc[idx, [a, b]].corr().iloc[0, 1])
    return r0, np.std(rs)


def game_level():
    gl = pd.read_parquet(R / "gamelog/2027_RS.parquet")
    gl["game_id"] = gl.GAME_ID.astype(str).str.zfill(10)
    gl["date"] = pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")
    pg = gl[["PLAYER_ID", "date", "game_id"]].rename(columns={"PLAYER_ID": "pid"})
    parts = []
    for date in DATES:
        o = pd.read_parquet(DL / f"defend_date/{date}__Overall.parquet")[["CLOSE_DEF_PERSON_ID", "PLAYER_POSITION",
                                                                          "D_FGA", "D_FGM"]]
        o = o.rename(columns={"CLOSE_DEF_PERSON_ID": "pid", "D_FGA": "cl_fga", "D_FGM": "cl_fgm"})
        for z, col, name in [("2_Pointers", "FG2A", "cl_fg2a"), ("3_Pointers", "FG3A", "cl_fg3a"),
                             ("Less_Than_6Ft", "FGA_LT_06", "cl_lt6")]:
            x = pd.read_parquet(DL / f"defend_date/{date}__{z}.parquet")[["CLOSE_DEF_PERSON_ID", col]]
            o = o.merge(x.rename(columns={"CLOSE_DEF_PERSON_ID": "pid", col: name}), on="pid", how="left")
        o["date"] = date
        parts.append(o)
    cl = pd.concat(parts).fillna({"cl_fg2a": 0, "cl_fg3a": 0, "cl_lt6": 0})
    cl = cl.merge(pg, on=["pid", "date"], how="left")
    print("closest rows without a game:", cl.game_id.isna().sum())
    game_ids = set(pg[pg.date.isin(DATES)].game_id) - BAD
    m = pairs()
    m = m[m.game_id.isin(game_ids)]
    ch = m.groupby(["game_id", "dfn"]).agg(ch_fga=("matchupFieldGoalsAttempted", "sum"), ch_fg2a=("fg2a", "sum"),
                                            ch_fg3a=("fg3a", "sum"), ch_sec=("sec", "sum")).reset_index().rename(
        columns={"dfn": "pid"})
    h = hustle()
    h = h[h.game_id.isin(game_ids)][["game_id", "pid", "contestedShots", "contestedShots2pt", "contestedShots3pt"]]
    b = box()
    b = b[b.game_id.isin(game_ids)][["game_id", "pid", "minutes", "team"]]
    b["min"] = b.minutes.map(mins)
    d = b[b["min"] > 0].merge(ch, on=["game_id", "pid"], how="left").merge(h, on=["game_id", "pid"], how="left")
    d = d.merge(cl.drop(columns=["date"]), on=["game_id", "pid"], how="left")
    d = d.fillna({c: 0 for c in ["ch_fga", "ch_fg2a", "ch_fg3a", "cl_fga", "cl_fg2a", "cl_fg3a", "cl_lt6", "ch_sec"]})
    bi = bio()[["player_id", "height"]].rename(columns={"player_id": "pid"})
    d = d.merge(bi, on="pid", how="left")
    posmap = cl.dropna(subset=["PLAYER_POSITION"]).drop_duplicates("pid").set_index("pid").PLAYER_POSITION
    d["pos"] = d.pid.map(posmap).map(pos3)
    d["hb"] = hband(d.height)
    box_fga = box()[box().game_id.isin(game_ids)].fieldGoalsAttempted.sum()
    print(f"\nGAME LEVEL: {len(game_ids)} games, {len(d)} defender-games; box FGA {box_fga}, charged "
          f"{d.ch_fga.sum():.0f} ({d.ch_fga.sum() / box_fga:.3f}), closest {d.cl_fga.sum():.0f} "
          f"({d.cl_fga.sum() / box_fga:.3f}), contested {d.contestedShots.sum():.0f} "
          f"({d.contestedShots.sum() / box_fga:.3f})")
    d.to_csv(OUT / "q3_defender_games.csv", index=False)
    rows = []
    dd = d[d["min"] >= 10].reset_index(drop=True)
    for c in ["ch_fga", "cl_fga", "contestedShots", "ch_fg2a", "cl_fg2a", "ch_fg3a", "cl_fg3a", "cl_lt6",
              "contestedShots2pt", "contestedShots3pt"]:
        dd[c + "_r"] = dd[c] / dd["min"] * 36
    for a, bcol, lab in [("ch_fga", "cl_fga", "charged vs closest, all"), ("ch_fg2a", "cl_fg2a", "charged vs closest, twos"),
                         ("ch_fg3a", "cl_fg3a", "charged vs closest, threes"), ("ch_fg2a", "cl_lt6",
                                                                                "charged twos vs closest under 6 ft"),
                         ("cl_fga", "contestedShots", "closest vs contested, all"),
                         ("ch_fga", "contestedShots", "charged vs contested, all"),
                         ("cl_fg3a", "contestedShots3pt", "closest vs contested, threes"),
                         ("cl_fg2a", "contestedShots2pt", "closest vs contested, twos")]:
        r1, s1 = corr_boot(dd, a, bcol)
        r2, s2 = corr_boot(dd, a + "_r", bcol + "_r")
        rows.append(dict(pair=lab, n=len(dd), r_counts=r1, se_counts=s1, r_per36=r2, se_per36=s2))
    t = pd.DataFrame(rows)
    print("\nPER DEFENDER-GAME CORRELATIONS (10+ minutes; se by resampling games)")
    print(t.round(3).to_string(index=False))
    t.to_csv(OUT / "q3_game_corr.csv", index=False)
    return d


def ratio_table(d, by, extra=""):
    g = d.groupby(by, observed=True).agg(n=("pid", "size"), charged=("ch_fga", "sum"), closest=("cl_fga", "sum"),
                                         ch2=("ch_fg2a", "sum"), cl2=("cl_fg2a", "sum"), ch3=("ch_fg3a", "sum"),
                                         cl3=("cl_fg3a", "sum"), lt6=("cl_lt6", "sum"),
                                         contested=("contestedShots", "sum"))
    g["closest_per_charged"] = g.closest / g.charged
    g["twos"] = g.cl2 / g.ch2
    g["threes"] = g.cl3 / g.ch3
    g["under6ft_per_charged_two"] = g.lt6 / g.ch2
    g["contested_per_closest"] = g.contested / g.closest
    return g[["n", "charged", "closest", "closest_per_charged", "twos", "threes", "under6ft_per_charged_two",
              "contested_per_closest"]]


def season_level():
    rows = []
    bi = bio()[["player_id", "height"]].rename(columns={"player_id": "pid"})
    for s in range(2018, 2027):
        ms = pd.read_parquet(R / f"dashboards/matchups/season/{s}_RS.parquet")
        ms["fg2a"] = ms.MATCHUP_FGA - ms.MATCHUP_FG3A
        ch = ms.groupby("DEF_PLAYER_ID").agg(ch_fga=("MATCHUP_FGA", "sum"), ch_fg3a=("MATCHUP_FG3A", "sum"),
                                             ch_fg2a=("fg2a", "sum"), ch_sec=("MATCHUP_TIME_SEC", "sum"))
        o = pd.read_parquet(R / f"dashboards/tracking/defend_overall/{s}_RS.parquet").set_index("CLOSE_DEF_PERSON_ID")
        t2 = pd.read_parquet(R / f"dashboards/tracking/defend_2_pointers/{s}_RS.parquet").set_index(
            "CLOSE_DEF_PERSON_ID")
        t3 = pd.read_parquet(R / f"dashboards/tracking/defend_3_pointers/{s}_RS.parquet").set_index(
            "CLOSE_DEF_PERSON_ID")
        t6 = pd.read_parquet(R / f"dashboards/tracking/defend_less_than_6ft/{s}_RS.parquet").set_index(
            "CLOSE_DEF_PERSON_ID")
        hp = pd.read_parquet(R / f"dashboards/hustle/players/{s}_RS.parquet").drop_duplicates("PLAYER_ID").set_index(
            "PLAYER_ID")
        x = ch.join(o[["PLAYER_NAME", "PLAYER_POSITION", "D_FGA"]], how="inner")
        x = x.join(t2.FG2A).join(t3.FG3A).join(t6.FGA_LT_06).join(hp[["CONTESTED_SHOTS", "MIN"]])
        x = x.rename(columns={"D_FGA": "cl_fga", "FG2A": "cl_fg2a", "FG3A": "cl_fg3a", "FGA_LT_06": "cl_lt6",
                              "CONTESTED_SHOTS": "contestedShots", "MIN": "min"}).fillna(0)
        x["season"] = s
        rows.append(x.rename_axis("pid").reset_index())
    d = pd.concat(rows, ignore_index=True)
    d = d.merge(bi, on="pid", how="left")
    d["pos"] = d.PLAYER_POSITION.map(pos3)
    d["hb"] = hband(d.height)
    d.to_csv(OUT / "q3_defender_seasons.csv", index=False)
    dd = d[d.ch_fga >= 300].copy()
    out = []
    for s, g in dd.groupby("season"):
        out.append(dict(season=s, players=len(g), r_counts=g[["ch_fga", "cl_fga"]].corr().iloc[0, 1],
                        r_per_min=(g.ch_fga / g.ch_sec).corr(g.cl_fga / g.ch_sec),
                        r_ratio_closest_twos=(g.cl_fg2a / g.ch_fg2a).corr(g.height),
                        r_contested_closest=(g.contestedShots / g.ch_sec).corr(g.cl_fga / g.ch_sec),
                        sum_closest_per_charged=g.cl_fga.sum() / g.ch_fga.sum()))
    t = pd.DataFrame(out)
    print("\nSEASON LEVEL (defender-seasons with 300+ charged shots); rates per matchup second")
    print(t.round(3).to_string(index=False))
    t.to_csv(OUT / "q3_season_corr.csv", index=False)
    # year-to-year repeat of the ratio closest / charged
    dd["ratio"] = dd.cl_fga / dd.ch_fga
    nxt = dd[["pid", "season", "ratio"]].assign(season=dd.season - 1)
    yy = dd[["pid", "season", "ratio"]].merge(nxt, on=["pid", "season"], suffixes=("", "_next"))
    print("year-to-year correlation of closest/charged:", round(yy.ratio.corr(yy.ratio_next), 3), "n", len(yy))
    return d


def main():
    d = game_level()
    print("\nGAME LEVEL by position (10+ minutes)")
    print(ratio_table(d[d["min"] >= 10], "pos").round(3).to_string())
    print(ratio_table(d[d["min"] >= 10], "hb").round(3).to_string())
    s = season_level()
    ss = s[s.ch_fga >= 300]
    print("\nSEASON LEVEL by position, 2018-2026")
    print(ratio_table(ss, "pos").round(3).to_string())
    print(ratio_table(ss, "hb").round(3).to_string())
    print("\nby season and height")
    print(ss.groupby(["season", "hb"], observed=True).apply(lambda g: g.cl_fga.sum() / g.ch_fga.sum()).unstack()
          .round(3).to_string())
    ss = ss.assign(excess=(ss.cl_fga - ss.ch_fga) / ss.ch_sec * 3600, ratio=ss.cl_fga / ss.ch_fga)
    cols = ["season", "PLAYER_NAME", "PLAYER_POSITION", "height", "ch_fga", "cl_fga", "ratio", "cl_lt6"]
    big = ss[ss.season >= 2025].sort_values("ratio")
    print("\n2025-2026: closest defender on far MORE shots than charged (ratio), 300+ charged")
    print(big.tail(15)[cols].round(2).to_string(index=False))
    print("\n... and on far FEWER")
    print(big.head(15)[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
