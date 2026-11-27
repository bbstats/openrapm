"""Question 1: the blocker and the shooting fouler against the shot log's closest defender.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q1_certain.py > .../out/q1.txt
"""
import numpy as np
import pandas as pd

from common import OUT, ROOT, SPOTS, bio, floor, joined

pd.set_option("display.width", 200)


def rate_table(df, by, hit):
    g = df.groupby(by, observed=True)
    t = pd.DataFrame({"shots": g.size(), "closest_is_named": g[hit].mean()})
    t["se"] = np.sqrt(t.closest_is_named * (1 - t.closest_is_named) / t.shots)
    t["median_def_dist"] = g.def_dist.median()
    return t.round(3)


def describe_named(df, who, label):
    b = bio()
    df = df.copy()
    df["hit"] = (df[who] == df.def_id).astype(int)
    df["named_h"] = df[who].map(b.height)
    df["log_h"] = df.def_id.map(b.height)
    df["named_pos"] = df[who].map(b.pos).map({1: "G", 2: "F", 3: "C"})
    df["log_pos"] = df.def_id.map(b.pos).map({1: "G", 2: "F", 3: "C"})
    df["s_h"] = df.shooter.map(b.height)
    df["dist_band"] = pd.cut(df.def_dist, [-1, 1, 2, 3, 4, 6, 100], right=False,
                             labels=["0-1", "1-2", "2-3", "3-4", "4-6", "6+"])
    df["in_band"] = pd.cut(df.shot_dist, [-1, 3, 6, 10, 16, 23.7, 100], right=False,
                           labels=["0-3", "3-6", "6-10", "10-16", "16-23.7", "23.7+"])
    print(f"\n==================== {label}: {len(df)} shots; the named man is the log's closest defender "
          f"{df.hit.mean():.4f} (se {np.sqrt(df.hit.mean() * (1 - df.hit.mean()) / len(df)):.4f})")
    print(f"named man on the floor (d1..d5): {df.apply(lambda r: r[who] in [r.d1, r.d2, r.d3, r.d4, r.d5], axis=1).mean():.4f}")
    print("\n-- by shot location (pipeline spot)")
    print(rate_table(df, "spot", "hit").reindex(SPOTS).to_string())
    print("\n-- by the play-by-play's shot distance")
    print(rate_table(df, "in_band", "hit").to_string())
    print("\n-- by the log's closest-defender distance (ft)")
    print(rate_table(df, "dist_band", "hit").to_string())
    print("\n-- by how the possession reached the shot")
    print(rate_table(df, "context", "hit").to_string())
    print("\n-- the distance of the log's closest defender on these shots, percentiles (ft)")
    q = [0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    tab = pd.DataFrame({"all": df.def_dist.quantile(q), "named_is_closest": df[df.hit == 1].def_dist.quantile(q),
                        "named_is_not": df[df.hit == 0].def_dist.quantile(q)}).round(1)
    tab.loc["mean"] = [df.def_dist.mean(), df[df.hit == 1].def_dist.mean(), df[df.hit == 0].def_dist.mean()]
    tab.loc["n"] = [len(df), df.hit.sum(), (1 - df.hit).sum()]
    print(tab.round(2).to_string())
    print("\n-- one-foot histogram of the closest-defender distance, share of shots")
    hist = pd.cut(df.def_dist, list(range(0, 13)) + [100], right=False).value_counts(normalize=True).sort_index()
    print(hist.round(3).to_string())
    miss = df[df.hit == 0]
    print(f"\n-- where the named man is NOT the log's closest defender ({len(miss)} shots)")
    print(f"named man taller than the logged defender: {(miss.named_h > miss.log_h).mean():.3f}; "
          f"same height {(miss.named_h == miss.log_h).mean():.3f}; shorter {(miss.named_h < miss.log_h).mean():.3f}")
    print(f"mean height named {miss.named_h.mean():.1f} in, logged {miss.log_h.mean():.1f} in, shooter {miss.s_h.mean():.1f} in")
    hit = df[df.hit == 1]
    print(f"where he IS: mean height named {hit.named_h.mean():.1f}, shooter {hit.s_h.mean():.1f}")
    print("positions, named man (rows) by logged defender (columns), count:")
    print(pd.crosstab(miss.named_pos, miss.log_pos).to_string())
    print("\n-- hit rate by the named man's position")
    print(rate_table(df, "named_pos", "hit").to_string())
    df["hdiff"] = pd.cut(df.named_h - df.s_h, [-30, -3, 0, 3, 6, 30], right=False,
                         labels=["<-3", "-3..0", "0..3", "3..6", "6+"])
    print("\n-- hit rate by the named man's height minus the shooter's (in)")
    print(rate_table(df, "hdiff", "hit").to_string())
    return df


def match_quality(j):
    """Does a bad order match explain any of it?  The log's own shot distance against the play-by-play's."""
    j = j.copy()
    j["dist_gap"] = (j.log_dist - j.shot_dist).abs()
    j["clock_gap"] = (j.log_clock - j.clock_s)
    print("\n==================== match quality, all ok attempts")
    print("abs gap between the log's shot distance and the play-by-play's, quantiles:",
          j.dist_gap.quantile([.5, .9, .95, .99]).round(1).to_dict())
    print("log clock minus play-by-play clock, quantiles:", j.clock_gap.quantile([.01, .05, .5, .95, .99]).round(1).to_dict())
    j["good"] = (j.dist_gap <= 4) & (j.clock_gap.between(-2, 6))
    print(f"share with distance within 4 ft and clock gap -2..6 s: {j.good.mean():.4f}")
    for who, label in [("blocker_id", "blocked"), ("fouler_id", "made with shooting foul")]:
        s = j[j[who] > 0]
        s = s.assign(hit=(s[who] == s.def_id))
        print(f"{label}: hit when match looks good {s[s.good].hit.mean():.4f} (n {s.good.sum()}), "
              f"when it looks off {s[~s.good].hit.mean():.4f} (n {(~s.good).sum()})")
    return j


def fouled_misses(j):
    """A missed shot with a shooting foul is not a field-goal attempt: is it absent from the log?"""
    raw = pd.read_parquet(ROOT / "data/tracking/shotlog_openml/dataset_42806.pq",
                          columns=["GAME_ID", "player_id", "FGM", "PTS_TYPE"])
    raw["game_id"] = "00" + raw.GAME_ID.astype("int64").astype(str).str.zfill(8)
    raw["shooter"] = raw.player_id.astype("int64")
    logn = raw.groupby(["game_id", "shooter"]).size().rename("log_n")
    f = floor()
    fga = f[f.action_type.isin(["Made Shot", "Missed Shot"])].groupby(["game_id", "person_id"]).size()
    fga.index.names = ["game_id", "shooter"]
    # shooting-foul trips with no field-goal attempt at that clock: 2 or 3 free throws to the fouled shooter
    ft = f[f.action_type == "Free Throw"]
    trips = ft[ft.sub_type.str.contains("of 2|of 3", regex=True) & ft.sub_type.str.startswith("Free Throw 1")]
    shots_at = f[f.action_type.isin(["Made Shot"])][["game_id", "period", "clock_s", "person_id"]].drop_duplicates()
    m = trips.merge(shots_at, on=["game_id", "period", "clock_s", "person_id"], how="left", indicator=True)
    nofga = m[m._merge == "left_only"].groupby(["game_id", "person_id"]).size()
    nofga.index.names = ["game_id", "shooter"]
    t = pd.concat([logn, fga.rename("pbp_fga"), nofga.rename("fouled_miss_trips")], axis=1).fillna(0)
    t = t[t.log_n > 0]
    t["excess"] = t.log_n - t.pbp_fga
    print("\n==================== missed shots with a shooting foul")
    print(f"shooter-games in the log {len(t)}; log rows {int(t.log_n.sum())}; the play-by-play's FGA for them "
          f"{int(t.pbp_fga.sum())}; two- and three-shot free-throw trips with no made shot at that clock "
          f"(the fouled misses, plus a few away-from-the-ball fouls) {int(t.fouled_miss_trips.sum())}")
    print("log rows minus play-by-play FGA, per shooter-game:", t.excess.value_counts().sort_index().to_dict())
    print(f"correlation of that excess with the fouled-miss trips: {np.corrcoef(t.excess, t.fouled_miss_trips)[0, 1]:.3f}")
    print(f"share of shooter-games where log rows equal FGA exactly: {(t.excess == 0).mean():.4f}; "
          f"among shooter-games with at least one fouled-miss trip: {(t[t.fouled_miss_trips > 0].excess == 0).mean():.4f}")


def main():
    j = joined()
    ok = j[j.ok]
    print(f"rows {len(j)}; both fives known {j.valid.mean():.4f}; true defender on the floor among those "
          f"{j[j.valid].def_on_floor.mean():.4f}; rows used {len(ok)}")
    print(f"blocked shots {int((ok.blocker_id > 0).sum())}, made shots with a shooting foul {int((ok.fouler_id > 0).sum())}")
    print("\nblock rate by the log's closest-defender distance band:")
    print(ok.groupby("band", observed=True).blocker_id.apply(lambda s: (s > 0).mean()).round(4).to_string())
    blk = describe_named(ok[ok.blocker_id > 0], "blocker_id", "BLOCKED SHOTS: the blocker")
    fl = describe_named(ok[ok.fouler_id > 0], "fouler_id", "MADE SHOTS WITH A SHOOTING FOUL: the fouler")
    print(f"\nmade shots with a fouler: pipeline and_one flag set {fl.and_one.mean():.3f}; "
          f"made shots with and_one but no fouler found {int(((ok.and_one == 1) & (ok.fouler_id == 0)).sum())}")
    print(f"and-ones by value: {fl.groupby('value').size().to_dict()}")
    match_quality(ok)
    fouled_misses(j)
    blk.to_parquet(OUT / "q1_blocked.parquet")
    fl.to_parquet(OUT / "q1_fouled.parquet")


if __name__ == "__main__":
    main()
