
**Experiment 156, results (2026-12-28, read only; `outputs/bigmen156/read/`, logs `outputs/bigmen156_*.log`).**

**Read 1: it stands, and nothing since December has moved it.** Big men against the average player, 2018-2026, today's width
settings, positive when they defend better than rated:

| build | defense target | standard error | seasons above 0 | as scored | standard error | seasons above 0 | three-point part |
|---|---|---|---|---|---|---|---|
| `poly152` | +0.524 | 0.070 | 9 of 9 | +0.376 | 0.126 | 7 of 9 | -0.163 |
| `noise_poly152` | +0.524 | 0.070 | 9 of 9 | +0.377 | 0.127 | 7 of 9 | -0.162 |
| `est151a` | +0.525 | 0.076 | 9 of 9 | +0.375 | 0.132 | 7 of 9 | -0.166 |
| `wing149` | +0.512 | 0.067 | 9 of 9 | +0.362 | 0.122 | 7 of 9 | -0.165 |

The new width settings change `wing149`'s ratings, by up to 0.18 for a five, and this figure in the fourth digit only.

**Read 2: where it is lost**, own width, 2018-2026, one big man on the floor, the credits adding up exactly:

| step | defense target | standard error | as scored |
|---|---|---|---|
| the held-back games ask for | +1.051 | 0.074 | +0.921 |
| credited by the box-score prior | +0.125 | 0.012 | +0.125 |
| credited by Box Adj | +0.676 | 0.058 | +0.676 |
| taken back by the prior's scale | -0.132 | 0.024 | -0.132 |
| credited by +/- | +0.009 | 0.008 | +0.009 |
| taken back by the shrink | -0.151 | 0.012 | -0.151 |
| left over | +0.522 | 0.071 | +0.392 |

Before the two pulls the prior is 0.24 short. The season's games add 0.01 of it.

**Read 3: one explanation of five meets the rule.**

| explanation | figure | of the 0.522 | standard error | same sign | spreads outside the copies | named |
|---|---|---|---|---|---|---|
| the pulls toward zero | 0.282 | 54% | 0.034 | 9 of 9 | 14.1 | yes |
| the target takes out opponents' threes | 0.130 | 25% | 0.065 | 6 of 9 | 4.0 | no |
| the first big man less the second | 0.766 | 147% | 0.625 | 7 of 9 | 2.5 | no |
| more playing time less fewer | -0.087 | 17% | 0.108 | 6 of 9 | -0.8 | no |
| more blocks less fewer | 0.342 | 65% | 0.135 | 7 of 9 | 3.0 | no |

- A five has no big man on 1.4% of defensive possessions, one on 36.5%, two on 57.1% and three on 5.0%, so the first big
  man's figure rests on almost nothing. The second reads +0.708, standard error 0.112, 9 of 9.
- Blocks missed the rule by one season: big men with more blocks are 0.725 too low, those with fewer 0.383. A lead.
- The offense end reads +0.13, standard error 0.09, 6 of 9 seasons: big men are not paid back there.

**Read 4: every era on the target, not as scored.** The tallest third against everyone else, width free:

| era | listed, target | standard error | listed, as scored | standard error | estimate, target | standard error | estimate, as scored | standard error |
|---|---|---|---|---|---|---|---|---|
| 1997-2006 | +0.575 | 0.099 | +0.271 | 0.124 | +0.510 | 0.115 | +0.159 | 0.121 |
| 2007-2016 | +0.408 | 0.065 | +0.084 | 0.112 | +0.398 | 0.115 | -0.006 | 0.136 |
| 2017-2026 | +0.721 | 0.102 | +0.566 | 0.148 | +0.531 | 0.085 | +0.294 | 0.133 |
| 30 seasons | +0.568 | 0.056 | +0.307 | 0.081 | +0.480 | 0.060 | +0.149 | 0.076 |

- **The three-point part is not luck.** With a big man on the floor opponents make more threes than their own percentages say
  in 27 of 30 seasons, 0.192 points per 100 at own width, standard error 0.041; by era 0.164, 0.278 and 0.133. The defense
  target takes three quarters of such makes off, so it credits big men with points that opponents do score. 40% of the
  30-season miss at own width, 0.643 on the target against 0.387 as scored, is that and, before 2007, free throws.
- The estimate of size finds 78% of the listed third's possessions.

**Read 5: met on the target, by both sortings.** What the held-back games would multiply a rating before the pulls by:

| era | the gap between the groups, listed | the player's own part, listed | difference in standard errors | the gap, estimate | the own part, estimate | difference in standard errors |
|---|---|---|---|---|---|---|
| 1997-2006 | 1.109 | 0.835 | 5.7 | 1.023 | 0.834 | 3.5 |
| 2007-2016 | 0.973 | 0.759 | 5.9 | 0.930 | 0.758 | 3.8 |
| 2017-2026 | 1.075 | 0.683 | 5.9 | 0.946 | 0.689 | 4.3 |

The pulls suit a player's distance from his own group and not the distance between the groups. As scored the difference is
2.6, 1.3 and 3.5 standard errors by the listed third and 1.2, 0.3 and 2.0 by the estimate's.

**Reads 6 and 7: no fix comes out of it.** The change in the within-season error over 30 seasons, negative better:

| correction | sorted by | size | as scored | standard error | seasons better | 2007-2016 as scored | on the defense target |
|---|---|---|---|---|---|---|---|
| one level, fitted on the target | listed | 0.655 | +0.006 | 0.030 | 12 of 30 | +0.091 | -0.134 |
| one level, fitted on the target | estimate | 0.564 | +0.024 | 0.025 | 11 of 30 | +0.061 | -0.084 |
| the gap kept off the pulls | listed | 0.685 | +0.024 | 0.032 | 11 of 30 | +0.112 | -0.125 |
| the gap kept off the pulls | estimate | 0.780 | +0.090 | 0.039 | 11 of 30 | +0.144 | -0.062 |
| one level, fitted as scored, after the fact | listed | 0.319 | -0.029 | 0.015 | 18 of 30 | +0.013 | |
| one level, fitted as scored, after the fact | estimate | 0.211 | -0.008 | 0.009 | 17 of 30 | +0.006 | |

- **Read 7 fails its bar**, below 0 in every era and below -0.018 by the estimate's third.
- The most any single level could gain with hindsight is -0.012 by the estimate's third and -0.032 by the listed third, which
  no rating may use. 2007-2016 does not gain at the best size either.
- *Why keeping the gap overshoots:* the groups' averages are 2.3 apart, and a big man in for a smaller player adds 1.0 to a
  five's rating before the pulls, playing time and team held equal: the five's own parts fall by the other 1.3. The pulls take
  0.69 off the first and 0.30 off the second.

**What it says.** Big men are rated about half a point too low on defense on the target the rating is fitted to, and about
0.4 as scored in 2018-2026. Half of it is the pulls toward zero and the rest, 0.24, is the prior not crediting enough even before
them. A part of the figure on the target is opponents' threes, real points the target sets aside. A correction by size
does not pass the test that decides. **Nothing is built or proposed.**

**Limits.** The figure is relative: perimeter defenders with easy covers read 0.45 to 0.52 too high in the same fit. The
reads stop before the swap step, which widens the gap between the groups' average defense by a further 0.04 in 2018-2026.
Reads 5 to 7 were written after reads 1 to 4 on the same seasons. The credits use the box-score prior and Box Adj before the
prior's scale, and count 0 for the one player in each of six seasons with no defense row.

**The guesses.** Right: it stands at +0.35 to +0.55; the three-point part about 0.15; the box-score prior under half; every
era above 0 on the target; the own part 0.7 to 0.85. Wrong: the pulls under half, they are 54%; the group part 1.2 to 1.5, it
is 1.05; both corrections gaining as scored; a kept gap near 0.3. Not settled: the first big man against the second.
