

## Experiment 156: why big men are rated too low on defense (the owner, 2026-12-28, about 3 AM: "Ok go for it (but compact/clear out first)", on "look into why big men are rated too low on defense, using saved games only, with nothing built or published"; registered before any result)

**What his word covers.** Reads of saved held-back games. No build, no setting, no publish, no push.

**The figure.** On held-back games of 2018-2026, the miss on the defense target with one big man on the floor, against the
average player, positive when they defend better than rated: +0.466 on `rd143`, +0.512 on `wing149`, +0.558 on `oncourt150`
("Against the average player", 2026-12-08; "Experiment 150", reading 7). Big men are each held-back set's top third of
defenders by the mean listed height of the attackers they guarded. A listing sorts players here and enters no rating. It was
never read on `est151a` or on `poly152`, today's ratings.

**Read 1: is it still there.** `scratch/2026-12-10_no_body/lean150.py` on `poly152`, with `noise_poly152` for how far it moves
by itself. `est151a` and `wing149` are extracted again beside it, so that all four are read at today's width settings; the
December figures were read at the old ones.
- **It stands** if on `poly152` the big men read above 0 by 2 standard errors or more on the defense target, in 8 of 9 seasons
  or more, and above 0 by 2 standard errors or more as scored.
- *Changed from the handoff, before any number:* the handoff also asked for 8 of 9 seasons as scored. The study's own build
  read 7 of 9 there, so that part would have failed the finding it is meant to check. The rating is fitted to the target.
- If it does not stand, it is recorded, the owner is told, and the work stops.

**Read 2, only if it stands: where it is lost.** `scratch/2026-12-28_big_men/read156.py`. The miss is taken with no width
terms and with the offense's rating the same throughout, so the lean is a sum: what the held-back games ask for with no
defense rating at all, less what each part of the rating credits, in this order: the box-score prior, Box Adj, the prior's
scale, +/-, the shrink of step 4. The five credits and the lean left over add up exactly.

**Read 3, the explanations.** Each is named a cause only if taking it out removes half the lean or more, with the same sign
in 8 of 9 seasons or more, and the real figure stands 2 spreads or more outside 100 shuffled copies.

| explanation | the figure | the shuffled copy |
|---|---|---|
| the pulls toward zero: the prior's scale and the shrink | the lean after both, less the lean before both | big men's label handed around among players of the same team and playing time |
| the defense target takes out opponents' threes | the lean on the target, less the lean as scored | the same |
| it is a lineup matter | the first big man on the floor, less the second | the same |
| it belongs to starters, or to the bench | big men with more playing time, less those with less, cut at the possession-weighted middle | the halves handed around among the big men |
| it belongs to shot blockers, or to the others | the same by blocks per 100 in the fit games | the same |

**Read 4, every era.** The 30 seasons with big men as the tallest third by listed height, by possessions, against everyone
else, on the defense target and as scored, by era 1997-2006, 2007-2016 and 2017-2026. Beside it the top third by
`height_in_from_stats`, the estimate of size from on-court stats that Box Adj already reads: whether an input the rating may
use finds the same players. The two are read on 2018-2026 too, beside the big men of read 1.

**Shown, deciding nothing:** the offense end of the same fits; how often a five has none, one, or two or more big men; and
2026's big men by name with their defense rating.

**The guess, before any number:** it stands at +0.35 to +0.55. The pulls toward zero are under half of it, the three-point
part about 0.15, the first big man reads higher than the second, and the box-score prior credits less than half of what the
games ask for. All three eras are above 0.
