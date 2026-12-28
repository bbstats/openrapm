
### Experiment 155: result (2026-12-28; `share155a`, the pairs' share 0.9, 12:00 to 1:15 AM, `share155b`, 0.8, 1:15 to 2:28 AM, one process below normal priority; `outputs/share155/driver.log`, `verdict_a.log`, `verdict_b.log`, `outputs/share155a_chain.log`, `share155b_chain.log`; rows 155 and 155b of `experiments/runs.csv`)

**Neither build passes. Recorded; the owner is told; the work stops here.** The pairs' share stays 1.0 and the four width
settings stay halfway, as shipped.

**The checks held.** At a share of 1.0 the saved box-score prior gives `poly152`'s step-3 rows to the last digit for 2005, 2015,
2019 and 2026 on one thread (six threads moved them by up to 7.5e-13), and `openrapm rate` from nothing with the flag at 1.0
gives 2019's. In both builds `openrapm folds` rated all 30 whole seasons again with a largest gap of 0. 1,238 tests pass.

**Within-season, against `poly152`**, the shipped stage, every stint; below 0 is better:

| build | 1997-2006 | 2007-2016 | 2017-2026 | all 30 | standard error | z | seasons better |
|---|---|---|---|---|---|---|---|
| share 0.9 | -0.032 | -0.027 | -0.013 | -0.024 | 0.005 | -4.67 | 26 |
| share 0.8 | -0.012 | -0.008 | +0.001 | -0.006 | 0.008 | -0.80 | 16 |
| noise control | -0.018 | +0.001 | +0.003 | -0.005 | 0.006 | -0.71 | 18 |

**Year over year as built**, team-game, 56 readings, and the regulars' spread, mean of the 30 seasons:

| build | against `est151a` | z | against `poly152` | z | spread against `est151a`, offense | defense |
|---|---|---|---|---|---|---|
| share 1.0, the old four width settings | +0.067 | +2.22 | +0.046 | +8.82 | 1.013 | 1.022 |
| share 0.9 | +0.058 | +2.12 | +0.037 | +6.39 | 1.011 | 1.019 |
| share 0.8 | +0.050 | +2.03 | +0.030 | +3.83 | 1.008 | 1.016 |
| share 1.0, halfway, shipped | +0.021 | +0.68 | | | 1.008 | 1.007 |

**By the rule.** 0.9 holds part 1, better in every era and past the bar in each, and fails part 2 against both.
0.8 fails part 1, 1997-2006 at -0.012 against the -0.018 asked and 2017-2026 at +0.001, and fails part 2 against both.

**Why it does not work, read after the result.**
- *Holding the pairs smaller barely narrows the ratings.* A tenth off the pairs takes 0.003 off the regulars' spread on each
  end. At 0.8 the offense is as narrow as the shipped ratings', 1.008, and the defense is not, 1.016 against 1.007: the
  shipped settings narrow the defense inside a team, 0.9968 to 0.9738, and a share of the pairs does not do the same.
- *Width alone is the better trade.* Going from the shipped width back to the old four, the pairs at full size, gains 0.037
  within a season and costs +0.046 year over year. A straight line between those two gives -0.030 at the 0.9 build's cost,
  where 0.9 gained 0.024, and -0.024 at the 0.8 build's, where 0.8 gained 0.006. So at any cost a share could reach, moving
  the width settings gains more than holding the pairs smaller.

**A flaw in the rule, which decided nothing.** The bar against `poly152`, z +2 or under, could hardly be passed by a wider
build: two tables that differ by width alone miss by a very steady amount, so 0.046 already reads z +8.82. Both builds also
fail the bar against `est151a`, the one that stood on 2026-12-25, by 0.12 and 0.03 of a z.

**Who moves.** Regulars' totals move a median 0.021 at 0.9 and 0.033 at 0.8, the largest 0.169 and 0.262. No season's top-rated
player changes in either build, and 2026's top 20 are the same 20 players.

**The setting stays in the package, off:** `PriorSettings.product_share` 1.0, `--product-share`.
`scratch/2026-12-28_pairs_share/rate_saved.py` rates 30 seasons on a saved box-score prior in 12 minutes in place of 89: use it for
any test of Box Adj that leaves the box-score prior as it is.
