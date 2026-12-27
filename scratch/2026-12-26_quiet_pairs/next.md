## NEXT, not started (written 2026-12-26): how hard each pair of inputs is held back in Box Adj

**The question.** Box Adj reads 1,830 pairs of its inputs an end, all held back equally hard (`PRODUCT_PENALTY` 3.2). Does
holding some kinds of pairs back harder than others predict better? The owner, 2026-12-26: "just pick one and write a handoff
for it"; this was rank 2 of that day's list, picked because its first read takes minutes. It is experiment 153, sheet row 164.
**He has not said to run it: ask before the first read.**

**What is known**
- *The base:* the pairs read -0.250 against the line without them, z -8.06, 29 of 30 seasons, -0.269 / -0.232 / -0.249 by era.
  Checked again 2026-12-26 from the saved sums in 66 seconds. Built, they kept -0.198 at the shipped width settings.
- *One strength for all is settled:* 1.8 reads -0.266, 3.2 -0.250, 5.6 -0.212; picked season by season -0.266. Do not search it again.
- *Noise has a price:* the same pairs on shuffled inputs cost +0.129 at 3.2. That is the room this idea has.
- *Trees add nothing beside the pairs:* -0.006, z -0.15.
- **The reason given to the owner for this idea was wrong.** "About 180 pairs carry half the weight" is what 1,830 draws from
  one normal distribution show: half the squared weight sits in 12.4% of such draws, against 12.3% of the pairs on offense and
  10.5% on defense; fourth moments 3.01 and 3.66 against 3.00. So nothing says a few pairs matter and the rest are noise.
  **Dropping the smallest pairs is not worth an arm.** What is open is whether *kinds* of pairs differ.
- *Expected gain:* 0 to -0.03, my guess, lower than the -0.02 to -0.06 told to the owner before that check. A quick no is likely.

**The first read, three arms.** Every one is solved on the seasons more than one from the rated one, half-life 8.

| arm | what differs | values |
|---|---|---|
| by end | offense's pairs and defense's | 1.8, 3.2, 5.6, 10 on each, 16 combinations |
| by kind | own x own, 300 pairs; own x surroundings, 864; surroundings x surroundings, 666 | 1.8, 3.2, 5.6, 10 on each, 64 combinations |
| by input | a pair's strength is 3.2 / (v_a v_b)^g, scaled to a geometric mean of 1.8, 3.2 or 5.6; v is the mean squared weight of an input's pairs in a first solve at 3.2 on the same training seasons, over its end's mean | g 0.5, 1, 2 |

- "Surroundings" are the 36 inputs on his teammates, his opponents and his team's shooting; the other 24 are his own.
- Each arm's setting for a rated season is the one with the lowest mean error on the seasons more than one from it
  (`chosen` in `scratch/2026-12-24_trees_on_line/read.py`). Report the whole grid too.
- *Control for "by kind" and "by input":* the same strengths handed to other inputs at random, three draws. It must gain nothing.

**The rule, my proposal: write it into `notes/DECISIONS.md` before the first run.** An arm goes forward if, against one
strength picked season by season (-0.266, not the -0.250), it is better in every era, by 0.02 or more over the 30 seasons, at a
paired z of -3 or lower, with its control inside z +-2. Under 0.02 a build could not show it: the noise control's standard
error is about 0.007. If two pass, the simpler goes, in the table's order. **If none passes, record it, tell the owner and stop.**

**Steps**
1. Ask the owner, then register the arms and the rule in `notes/DECISIONS.md`.
2. `.venv/Scripts/python scratch/2026-12-26_quiet_pairs/start.py`: must print a gap to the package of 0 for 2005, 2015 and
   2026. It holds `read`, `training`, `solve` (one strength per pair) and the kinds.
3. Write the arms on it. The 30 seasons took 66 seconds for two solves each, so about 90 settings is about an hour in one
   process; sum the training seasons once per rated season. Keep each season's errors on disk as they come.
4. On a pass: let `rating_line.HeavyColumns.penalty` take an array, choose it by a setting that is **off as shipped**, add a
   test beside `tests/test_products.py`, run the whole test suite, commit.
5. The test build against `poly152`, about 2.5 hours on two processes, longer than one background command may run: start it
   detached or go on with `REUSE=1`.
   `OPENRAPM_JOBS=2 bash scripts/experiment_chain.sh pairs153 points_with_expected_opponent_threes_late_as_scored "<the new flag>"`
6. Judge as always: check 151 better in every era beside `noise_poly152` (-0.005; 1997-2006 alone -0.018), check 63 at z +2 or
   under, every season's top-rated player and WOSA leader, the 2026 top 20. Then ask the owner before any full build.

**Traps**
- **The 6 AM job runs from this working tree.** Changing `PRODUCT_PENALTY` or a default publishes it the next morning.
- `HeavyColumns` multiplies its strength by the number of pairs in the solve / 1,000. Leaving pairs out makes the rest lighter,
  and an arm can win on that alone. `start.py`'s `solve` does not have this.
- Never choose a strength, or a kind, from the rated season or the ones beside it.
- Seasons before 2018 lack two inputs and 119 pairs an end: pass `second_prior.missing_columns` as `left_out`.
- A lighter hold widens the ratings and fails check 63 on width alone, as the pairs did at z +2.22. `matched152.py` reads it
  at equal width; its names are written in the file.
- On adoption, these follow: the four width numbers (check 156), the Power weights (check 166), the Bias column. The early
  columns' weights follow by themselves, solved beside the line at build time.

**Files.** Sums: `outputs/second_prior/poly152_line`, 3.2 GB. Per-player sums, if new inputs are wanted:
`outputs/second_prior/est151a_players`. The earlier reads: `scratch/2026-12-24_trees_on_line/`. Record: `notes/DECISIONS.md`,
"Experiment 152". Scratch and outputs are not in git: they are on this machine alone.

