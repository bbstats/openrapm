"""Question 4, the facts: closest-defender distance on the 2014-15 shot log.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/q4_facts.py > out/q4_facts.txt
"""
import numpy as np
import pandas as pd

from common import SPOTS, CONTEXTS, joined, OUT

pd.set_option("display.width", 220)
j = joined()
ok = j[j.ok & j.def_dist.notna()].copy()
ok["kind"] = np.select([ok.blocker_id > 0, (ok.made == 1) & (ok.fouler_id > 0), ok.made == 1],
                       ["blocked", "and-one (made + shooting foul)", "made, no foul"], "missed, not blocked")
ok["inner"] = pd.cut(ok.shot_dist, [-1, 6, 10, 100], right=False, labels=["0-6", "6-10", "10+"])


def spread(df, by):
    g = df.groupby(by, observed=True).def_dist
    t = pd.DataFrame({"shots": g.size(), "mean": g.mean(), "sd": g.std(), "p10": g.quantile(.1), "p25": g.quantile(.25),
                      "median": g.median(), "p75": g.quantile(.75), "p90": g.quantile(.9)})
    for b in ["0-2", "2-4", "4-6", "6+"]:
        t["share " + b] = df.assign(h=(df.band == b)).groupby(by, observed=True).h.mean()
    t["make"] = df.groupby(by, observed=True).made.mean()
    return t.round(3)


print(f"shots {len(ok)}")
print("\n== all shots")
print(spread(ok.assign(all="all"), "all").to_string())
print("\n== by shot location")
print(spread(ok, "spot").reindex(SPOTS).to_string())
print("\n== by how the possession reached the shot")
print(spread(ok, "context").reindex(CONTEXTS).to_string())
print("\n== by result (blocked / and-one / made / missed)")
print(spread(ok, "kind").to_string())
print("\n== by location and result: blocked, and-one, made no foul, missed not blocked (mean ft)")
print(ok.pivot_table(index="spot", columns="kind", values="def_dist", aggfunc="mean").reindex(SPOTS).round(2).to_string())
print(ok.pivot_table(index="spot", columns="kind", values="def_dist", aggfunc="size").reindex(SPOTS).to_string())
mk = ok[ok.made == 1]
print("\n== made shots: assisted against unassisted, by location")
t = mk.groupby(["spot", "assisted"]).def_dist.agg(["size", "mean", "median"]).unstack("assisted").reindex(SPOTS)
t[("gap", "assisted minus unassisted")] = t[("mean", 1)] - t[("mean", 0)]
print(t.round(2).to_string())
print(f"all makes: assisted mean {mk[mk.assisted == 1].def_dist.mean():.2f}, unassisted {mk[mk.assisted == 0].def_dist.mean():.2f}")

print("\n== within location, a make against a miss: mean distance, share 0-2 ft, share 6+ ft (blocked misses in and out)")
rows = []
for s in SPOTS:
    for inner in (["0-6", "6-10"] if s in ("rim", "paint") else [None]):
        d = ok[ok.spot == s] if inner is None else ok[(ok.spot == s) & (ok.inner == inner)]
        for lab, dd in [("with blocks", d), ("without blocked shots", d[d.blocker_id == 0])]:
            m, x = dd[dd.made == 1].def_dist, dd[dd.made == 0].def_dist
            if len(m) < 20 or len(x) < 20:
                continue
            se = np.sqrt(m.var() / len(m) + x.var() / len(x))
            rows.append(dict(spot=s, shot_dist=inner or "", misses=lab, makes=len(m), misses_n=len(x),
                             mean_make=m.mean(), mean_miss=x.mean(), make_minus_miss=m.mean() - x.mean(), se=se,
                             tight_make=(m < 2).mean(), tight_miss=(x < 2).mean(), open_make=(m >= 6).mean(),
                             open_miss=(x >= 6).mean()))
mm = pd.DataFrame(rows)
print(mm.round(3).to_string(index=False))
mm.to_csv(OUT / "q4_make_vs_miss.csv", index=False)

print("\n== make rate by band within location (the result's pull on distance, the other way round)")
print(ok.pivot_table(index="spot", columns="band", values="made", aggfunc="mean", observed=True).reindex(SPOTS).round(3).to_string())
print(ok.pivot_table(index="spot", columns="band", values="made", aggfunc="size", observed=True).reindex(SPOTS).to_string())
