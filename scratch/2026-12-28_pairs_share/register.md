

## Experiment 155: only the pairs' part of Box Adj held smaller, every other part at its old width (the owner, 2026-12-27, about 11:45 PM: "Run handoff", on `notes/HANDOFF.md` "NEXT"; registered before any result)

**What his word covers.** The read and the two test builds below, overnight. A full build, a switch of the settings, a publish
and a push are asked for again with the results.

**The question.** Reading pairs of inputs made the ratings wider, so on 2026-12-25 every rating was pulled in halfway to pass
the year-over-year test, and that cost 0.037 of the pairs' gain on the within-season test ("Experiment 152: the rescaling,
results"). Can the pairs' part alone be held smaller, the four width settings back at their old values, and keep more of it?

**The setting.** The pairs' share: Box Adj's weights on its 3,660 pairs times one number, the same on both ends, after the
line is solved, the other weights as solved. 1.0 is today and stays the shipped default. The old four width settings are
within factors 0.7663 and 0.9968, defense factor 0.8682 before 2017 and 0.8704 from 2017.

**The room.** The pairs at full size and the old four read -0.235 against `est151a` and the shipped halfway width -0.198, so a
smaller share cannot be expected to gain more than 0.037 over `poly152`.

**The read, from the saved sums, `outputs/second_prior/poly152_line`.** Each rated season's within-season error with the
pairs' weights at the shipped strength, 3.2, times 1.0, 0.9, 0.8, 0.7, 0.6 and 0.5, less the error at 1.0, by era. It is
before the shrink. The cost of a share is its mean over the 30 seasons.
- The two builds are the share whose cost is nearest 0.01 and the share whose cost is nearest 0.02; if that is one share,
  the second is the next smaller one.
- If 0.9 alone costs more than 0.037, it is recorded, the owner is told, and the work stops.

**The two test builds**, one after the other, named `share155a` for the larger share and `share155b` for the smaller, each
through `scripts/experiment_chain.sh` with `SHRINK_FLAGS="--within-factors 0.7663,0.9968 --defence-factor
0.8682,2017:0.8704"`, which reach the shrink and check 151.
- *A shorter first step.* The pairs' share changes nothing before Box Adj, so the box-score prior is `poly152`'s own, read
  from its saved boosters, not trained again: about 15 minutes in place of 89. It is used only if, at a share of 1.0, it
  gives `poly152`'s step-3 rows to the last digit for 2005, 2015, 2019 and 2026. Beside it, `openrapm rate` itself with the
  new flag at 1.0 rates 2019 from nothing and must give the same rows.
- *The same share in the held-back sets.* `openrapm folds` rates each whole season again before its sets and prints the
  largest gap to the step-3 table; every one of the 30 must read 0.

**The rule.** A build goes forward if all of these hold:
1. Check 151 against `poly152` is below 0 in every era, below -0.018 in 1997-2006 and below -0.005 over the 30 seasons, what
   the noise control `noise_poly152` reads there.
2. Check 63 *as built*, team-game, all 56 readings, is at z +2 or under against `est151a`, the bar the pairs cleared on
   2026-12-25, and against `poly152`.

If both builds pass, the one with the lower within-season error over 30 seasons goes. If neither passes, it is recorded, the
owner is told, and the work stops. Beside the rule, shown and deciding nothing: the regulars' spread on each end against
`poly152`'s and `est151a`'s, every season's top-rated player and the 2026 top 20. WOSA needs the regular-season ratings
of a full build, so its leaders are shown only then, before any adoption is asked.

**The guess before the run:** 0 to -0.02 against `poly152`. The gain sits inside a room of 0.037, about five of the noise
control's standard errors, so a small true gain can fail this rule; that is a tie, not proof of nothing.
