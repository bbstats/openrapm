## NEXT, APPROVED, not started (written 2026-12-28, about 3 AM): why big men are rated too low on defense

**The owner's word:** 2026-12-28, "Ok go for it (but compact/clear out first)", on "look into why big men are rated too low on
defense, using saved games only, with nothing built or published". **Start without asking again.** It covers reads alone: no
build, no setting, no publish, no push. The next experiment number is 156, the next sheet row 168.

**What is known**, `notes/DECISIONS.md`, the wing defense study's table "Against the average player" and experiment 150's reading 7:

| build | on the defense target | standard error | seasons above 0 | as scored |
|---|---|---|---|---|
| `rd143`, 2026-12-08 | +0.466 | 0.060 | 9 of 9 | +0.315 |
| `wing149`, 2026-12-10 | +0.512 | | | +0.362 |
| `oncourt150`, 2026-12-10 | +0.558 | | | +0.408 |

- *What the number is:* on held-back games of 2018-2026, how much better the defense does with one big man on the floor than the
  ratings say, points per 100, against the average player. Big men are each fold's top third of defenders by the mean listed
  height of the attackers they guarded. Listed height sorts players for the read; it is never an input.
- *It is relative:* the same table has perimeter defenders with easy covers rated 0.4 to 0.5 too high. The two errors are one
  statement about the split between groups; the read cannot say the league's level is wrong.
- **It has never been read on `est151a` or on `poly152`, today's ratings.** The body estimate gave back most of what the listings'
  removal cost, and the pairs and the halfway width came after. It may be smaller, or gone.
- *With no box score read,* the tallest third goes with 1.04 fewer points allowed per 100 as scored, 30 of 30 seasons.

**Read 1, first: is it still there?** `scratch/2026-12-10_no_body/lean150.py --build poly152`, and `--build noise_poly152` for how
far it moves by itself, then `--compare`; about a minute a build. Beside it the same groups on the parts the extract saves: the
prior alone, before the shrink, after it. My proposed rule: it stands if big men read above 0 on `poly152` by 2 standard errors
or more, in 8 of 9 seasons or more, on the defense target **and** as scored. If it does not stand, record it, tell the owner
and stop.

**Read 2, only if it stands: where it comes from.** Four explanations, each with the number that would show it:

| explanation | what would show it |
|---|---|
| the shrink pulls the group's level toward 0 with everyone else's | the lean is much smaller before the shrink, `step3_sum_def`, than after |
| the defense target takes out opponents' threes that big men do allow | the lean as scored is well under the lean on the target: 0.15 of 0.51 on `wing149` |
| it is a lineup matter: one big man on the floor against two, or none | the lean differs by how many the five has |
| it belongs to some big men: starters or bench, rim protectors or not | the lean differs by playing time or by blocks per 100, each from the fold's fit games |

Name a cause only if taking it out removes half the lean or more, with the same sign in at least 8 of 9 seasons and a shuffled
copy at nothing. Then the 30 seasons, big men as the tallest third by listed height, since the matchups start in 2018: a fix
has to hold in every era. **Register both reads and the rule in `notes/DECISIONS.md` before any number; report and stop.**

**Traps**
- The extract applies today's halfway width settings to whatever build it is given (`PRODUCT.shrink`, read by check 151). So
  `poly152` read now against `wing149`'s December 10 file mixes the pairs with the width: extract `wing149` again into a new
  folder before comparing the two.
- Read it on the target the rating is fitted to and as scored, side by side; the three-point part is not a rating error by itself.
- Read it with the ratings' width free and at OpenRAPM's own width; believe what both say.
- Neither age, height, weight nor a column built from listings may become an input, so a fix by size has to come from on-court
  stats. Box Adj holds each team's total: it can only move credit from teammates to the big man.
- `lean150.py` writes under `outputs/oncourt150/lean/<build>/`; new scripts go in `scratch/2026-12-28_big_men/`.
- No edits under `src/` or `scripts/` between 5:50 and 7:30 AM.

**Report** as the owner likes it: what was read, the result as tables with one quantity a column, big men by name for 2026 with
their defense rating, and one question.

**Also open, not approved:** new inputs in pairs, rank 1 of the 2026-12-26 list.

