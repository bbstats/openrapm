"""Review probe 1: what the study's own per-season tables say when read other ways.  Reads CSVs only."""
import numpy as np
import pandas as pd

OUT = "outputs/wing_defense/"
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
rng = np.random.default_rng(7)


def stats(v, label):
    v = np.asarray(v, float)
    n = len(v)
    mean, se = v.mean(), v.std(ddof=1) / np.sqrt(n)
    flips = rng.choice([-1.0, 1.0], size=(20000, n))
    p_flip = float((np.abs((flips * v).mean(axis=1)) >= abs(mean)).mean())
    loo = np.array([np.delete(v, i).mean() for i in range(n)])
    order = np.sort(v)
    lag1 = np.corrcoef(v[:-1], v[1:])[0, 1]
    print(f"{label}: mean {mean:+.3f} se {se:.3f} t {mean / se:+.2f} median {np.median(v):+.3f} above0 {(v > 0).sum()}/{n} "
          f"signflip p {p_flip:.4f} | leave-one-out mean {loo.min():+.3f}..{loo.max():+.3f} | drop top3 "
          f"{order[:-3].mean():+.3f} drop top5 {order[:-5].mean():+.3f} trim10% {order[3:-3].mean():+.3f} | lag1 r {lag1:+.2f}")


# ------------------------------------------------------------------ C2: the contrast and its three parts
checks = pd.read_csv(OUT + "playoff_checks_seasons.csv")
d = checks[(checks.end == "defense") & (checks.what == "playoff difference") & (checks.together == "three")
           & (checks.rows == "all rows")]
for model in ("playoffs own-team, time", "playoffs"):
    wide = d[d.model == model].pivot_table(index="season", columns="trait", values="value")
    b = wide[["steals_per100", "blocks_per100", "height_in"]].to_numpy()
    print(f"\n== C2, {model}")
    contrast = b[:, 0] - b[:, 1] - b[:, 2]
    stats(contrast, "contrast steals - blocks - height")
    for signs in ((1, -1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1)):
        stats(b @ np.array(signs, float), f"  sign pattern {signs}")
    n, p = b.shape
    m, S = b.mean(axis=0), np.cov(b.T)
    t2 = n * m @ np.linalg.solve(S, m)
    f = (n - p) / (p * (n - 1)) * t2
    from scipy import stats as st
    print(f"  Hotelling T2 of the three differences against 0: T2 {t2:.2f}, F({p},{n - p}) {f:.2f}, p {st.f.sf(f, p, n - p):.4f}")
    print("  correlation of the three differences across seasons:\n", np.round(np.corrcoef(b.T), 2))
    for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026)):
        part = contrast[(wide.index >= lo) & (wide.index <= hi)]
        print(f"  {lo}-{hi}: mean {part.mean():+.3f} se {part.std(ddof=1) / np.sqrt(len(part)):.3f} above0 {(part > 0).sum()}/{len(part)}")
    if model == "playoffs own-team, time":
        own = pd.Series(contrast, index=wide.index)
        print("  the seasons, sorted:", own.sort_values().round(2).to_dict())

# ------------------------------------------------------------------ C2: the out-of-season slope against the in-sample t
oos = pd.read_csv(OUT + "playoff_out_of_season.csv")
slope = oos[(oos.together == "defense only") & (oos.end == "defense")].set_index("season").value
print("\n== C2, out-of-season slope (defense only):")
stats(slope.to_numpy(), "slope")
t_in = own.mean() / (own.std(ddof=1) / np.sqrt(len(own)))
print(f"  in-sample t of the contrast {t_in:.2f}; slope mean / its se {slope.mean() / (slope.std(ddof=1) / np.sqrt(len(slope))):.2f}; "
      f"1 - (30/29)/t^2 = {1 - (30 / 29) / t_in ** 2:.3f}")
print(f"  correlation across seasons of the season's own contrast with its out-of-season slope: {np.corrcoef(own.reindex(slope.index), slope)[0, 1]:+.3f}")
# the sizes projected: slope_s is about (m_-s . b_s) / (m_-s . m_-s) when the three columns are close to orthonormal
wide = d[d.model == "playoffs own-team, time"].pivot_table(index="season", columns="trait", values="value")[
    ["steals_per100", "blocks_per100", "height_in"]]
approx = []
for s in wide.index:
    m_other = wide.drop(index=s).mean().to_numpy()
    approx.append(m_other @ wide.loc[s].to_numpy() / (m_other @ m_other))
approx = np.array(approx)
print(f"  slope rebuilt from the per-season table alone (no stints): mean {approx.mean():.3f}, correlation with the reported slopes "
      f"{np.corrcoef(approx, slope.reindex(wide.index))[0, 1]:+.3f}")
# under a null: flip the sign of whole seasons at random and rebuild the slope the same way
null_means = []
for _ in range(2000):
    flipped = wide.to_numpy() * rng.choice([-1.0, 1.0], size=(len(wide), 1))
    total = flipped.sum(axis=0)
    vals = []
    for i in range(len(flipped)):
        m_other = (total - flipped[i]) / (len(flipped) - 1)
        vals.append(m_other @ flipped[i] / (m_other @ m_other))
    null_means.append(np.mean(vals))
null_means = np.array(null_means)
print(f"  the same rebuilt slope with whole seasons' signs flipped at random: median {np.median(null_means):+.2f}, "
      f"5%..95% {np.quantile(null_means, .05):+.2f}..{np.quantile(null_means, .95):+.2f}, share at or above {approx.mean():.2f}: "
      f"{(null_means >= approx.mean()).mean():.4f}")

# ------------------------------------------------------------------ C1 and C5 from 15's table
box = pd.read_csv(OUT + "settings_box_lean_seasons.csv")
box = box[(box.end == "defense") & (box.stage == "shipped")]
print("\n== C1: the lean on all held-back stints, defense")
for run in ("width free", "own width"):
    for trait in ("steals_per100", "blocks_per100", "height_in"):
        v = box[(box.run == run) & (box.model == "everyone") & (box.trait == trait) & (box.what == "lean")].set_index("season").value
        stats(v.to_numpy(), f"{run} {trait}")
        eras = [(lo, hi, v[(v.index >= lo) & (v.index <= hi)]) for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026))]
        print("     eras: " + "; ".join(f"{lo}-{hi} {e.mean():+.3f} se {e.std(ddof=1) / np.sqrt(len(e)):.3f}" for lo, hi, e in eras)
              + f" | first 15 {v.iloc[:15].mean():+.3f}, last 15 {v.iloc[15:].mean():+.3f}")
print("\n== C5: the late-and-close difference, defense, width free")
for trait in ("steals_per100", "blocks_per100", "height_in"):
    v = box[(box.run == "width free") & (box.model == "late") & (box.trait == trait)
            & (box.what == "difference in the setting")].set_index("season").value
    stats(v.to_numpy(), f"late {trait}")
print("\n== offense side of the playoff difference in 22's own-team fit (do the same traits move the attack?)")
j = pd.read_csv(OUT + "playoff_joint_seasons.csv")
j = j[(j.run == "width free") & (j.model == "playoffs own-team, time") & (j.together == "three") & (j.what == "playoff difference")]
for end in ("offense", "defense"):
    w = j[j.end == end].pivot_table(index="season", columns="trait", values="value")
    for trait in ("steals_per100", "blocks_per100", "height_in"):
        stats(w[trait].to_numpy(), f"{end} {trait}")
    stats((w.steals_per100 - w.blocks_per100 - w.height_in).to_numpy(), f"{end} contrast")
