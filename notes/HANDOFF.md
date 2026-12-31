# Handoff

**What this file is.**  Where the work stands, the next piece of work in full, what waits on the owner, and the
commands a session runs.  Its top was rewritten on 2026-11-24 for the next session, the Bias page's game results; the
file before it is in git at 2147bcb, and before the 2026-11-19 rewrite at a77b019.  `DECISIONS.md` is the permanent record and carries every number quoted here; read its measurement traps
before trusting a number.  `README.md` says what OpenRAPM is, `PIPELINE.md` how each part works, `GLOSSARY.md` what
each word means, `CONTRIBUTING.md` the writing rules, `CLAUDE.md` the owner's standing rules.

## Talking to the owner

- American English in everything shared: defense, offense, color.  Code names keep their spelling.
- No step numbers in messages.  The names: **box-score prior** (the LightGBM); **Box Adj** (the line on his teammates'
  and opponents' priors and his team's shooting with him on and off the court, added before the games are weighed);
  **+/-** (what the season's games add on top of the prior); **the shrink** (both parts multiplied by what holds up on
  held-back games); **defense factor** (the shrink's extra factor on defense, 0.8687 before 2017 and 0.8875 from 2017;
  never "dial").  Define each the first time it appears.
- Experiments by what they changed, never by number or code name; numbers only in the record files.
- Answer exactly what is asked.  Results as tables, one quantity per column, no parentheses, one TL;DR sentence.
- Within-season WOWY is what counts, and a win must hold in every era: 1997-2006, 2007-2016, 2017-2026.
- **No jargon ever.**  "how the box-score prior splits players into its five training groups", never "folds";
  "10 averaged versions, each trained on a random resample of players", never "bags"; "random draws", never "seeds";
  "full build", never "chain"; no formulas or letters.
- Decisions go through the question tool, with the numbers in the question and one outcome per option.  The owner
  does not read every message: a question stands alone.
- I write no prose for the site.  Wording is the owner's; a page change of mine adds data, a column, or a line the
  owner has already approved elsewhere.
- **Age is not an input to any rating** (the owner, 2026-11-18: "I want age removed!").  Never offer age, an age
  curve or age bands to the prior, to Box Adj, to a screen's candidates or to a tree stage.
- **Height and weight are not inputs either** (the owner, 2026-12-10: "we need to remove height and weight please.
  only 'stuff on the court' as inputs - minutes/poss played is the only one thats a little different that I
  accept").  Never offer `height_in`, `weight_lb` or a column built from listings, such as
  `attackers_guarded_height_in`, to the prior, Box Adj, a screen, a tree stage or Similarity.  Playing time stays,
  `games_started_share` among it, by his answer of the same day.  A height or weight estimated from on-court stats is
  allowed when cross-fitted by player groups, the listings only its answer key.  Until the removal is adopted the
  shipped lists still read both: experiment 150 measures the cost.
- The swap adjustment is off and the owner does not care about it (2026-11-19: "i dont care about the swap adjustment
  if we're not using it").  Do not raise it.  Box Adj is the swap adjustment's lesson moved into the prior.
- Before asking for a verdict, compare every season's top-rated player and WOSA leader in both tables, not 2026's
  alone: on 2026-11-19 two old seasons' WOSA leaders changed and the owner had answered on 2026.

## NEXT: nothing is registered or approved (written 2026-12-28, after experiment 156)

The next experiment number is 157, the next sheet row 169. Open and not approved, for the owner to pick from:
- New inputs in pairs, rank 1 of the 2026-12-26 list.
- A lead from experiment 156, not a finding: among big men, the ones with more blocks are rated further too low on defense,
  0.73 against 0.38, 7 of 9 seasons.

## BUILT 2026-12-31, not published: the Misc page, ScoRtg beside aUSG and TOvX, which leave the Players page (branch `misc-page`, checkout A:/code/spmm_misc)

The owner: "Let's just make a "Misc" page. ScoRtg, adj usage and the tov vs exp all belong there instead of main page". Record:
`notes/DECISIONS.md`, "Check: ScoRtg". No rating moves.
- **What it is:** `docs/misc.html`, a tab after Bias; `src/openrapm/data/scortg.py`, field `sr`, last in both ratings files.
- **To publish, on his word:** the code must reach the working tree the 6 AM job runs from as well as main, since main's page needs
  `sr` in every morning's file. Rewrite the two data files that day with `openrapm site --openrapm-decomposition`.
- **Lint:** main already carries lines over 120 characters from check 172, which `scripts/publish_check.sh` stops on.

## PUBLISHED 2026-12-29, main at dd8cb35: TOvX, turnovers over expected, a column after aUSG on the Players page (the owner: "Publish")

The owner, 2026-12-29: "I want TOvX (turnovers vs expected) ... Eventually to be used as potential openrapm feature.but for now
just on the site". Record: `notes/DECISIONS.md`, "Check: TOvX". No rating moves.
- **What it is:** `src/openrapm/data/turnovers.py`, field `tx`, last in both ratings files; `openrapm site
  --openrapm-decomposition` writes it, 16 seconds for 31 seasons, from the season panel. The hover text was put to him with
  the question and published on his word.
- **Live by 9:19 PM**, the page and both files byte for byte the commit's; GitHub's tests and the Pages build passed.
- **The morning job's dry run, 9:15 to 9:40 PM, ended clean:** no blank TOvX, every finished season the live file's, 2027's TOvX
  the same. 2027's totals moved 0.11 at most on the same games; the league's season-to-date hustle dashboards, asked for
  again, are the likely cause, not checked.
- **Waiting on the owner:** a Changelog row, his wording. **Not tested:** TOvX as an input of a rating.

## PUBLISHED 2026-12-29, main at 69bd6d7: the player-season page, Summary and Detail (the owner: "publish"), code pushed; a Changelog row waits for his wording

The owner, 2026-12-28: "I want a player level breakdown of any season they played ... HYPER-CLEAR about what stats contributed to
their total", every stat a row, then "a single number for 'Total RAPM adjustment'"; "key test here is shane battier in 2003".
Record: `notes/DECISIONS.md`, "The player-season page"; how it works: `PIPELINE.md`, the section of that name. No rating moves.
- **Built:** `docs/player-season.html`, opened by a click on a season on a player's page; 31 season files, 6 MB,
  `docs/data/player_seasons/`; `openrapm stat-credits` and `openrapm site --player-seasons`; the morning job's two calls,
  which wait until main has the season's file.
- **The morning job's dry run of 2026-12-29, 1:45 to 2:08 AM, ended clean:** both new calls ran in 84 seconds, all 14,388
  player-seasons match that run's ratings, and the finished seasons checked came out byte for byte the same. The league's log
  listed no game of December 28.
- **Detail replaced, 2026-12-29:** the Ratings page's Detail button shows each group's total, no split by end, from
  `player_seasons/totals.json`; Box score, Box Adj, On adj, Off adj, SOS, Leverage, SE and the Offense/Defense buttons left it.
  `decompose_openrapm.json` is still written, since `ratings_list.json` is cut from it, but no page reads it.
- **Summary, 2026-12-29:** a button joined to Detail: Stats, Tm/Opp and On/Off on offense, defense and total; the lit button
  tapped again goes back to the ratings.
- The first morning that remakes 2027's page is 2026-12-30: check that outputs/daily/last.txt carries no note on player
  seasons. The labels the About page does not have are mine, his to change.
- **Files:** `outputs/prior_models_product152_{y2003,a,b,c}.pkl`, 2.2 GB, the published build's boosters: keep them until
  the next build, then save that build's.

## DONE 2026-12-28: why big men are rated too low on defense (experiment 156, read only; nothing built, published or pushed)

`notes/DECISIONS.md`, "Experiment 156"; scripts in `scratch/2026-12-28_big_men/`, tables in `outputs/bigmen156/`.
- **It stands on today's ratings:** +0.524 on the defense target, 9 of 9 seasons, and +0.376 as scored. `poly152`, `est151a`
  and `wing149` read alike.
- **Half of it is the pulls toward zero**, the prior's scale and the shrink: 0.282 of 0.522, 9 of 9 seasons. The prior is 0.24 short
  before them; +/- adds 0.01.
- **Part of it is opponents' threes, and not luck:** they make more than their percentages against fives with big men in 27 of
  30 seasons, and the defense target takes three quarters of that off.
- **No fix by size passes:** the best single correction an on-court input could carry gains 0.012 with hindsight, and
  2007-2016 does not gain at all. Do not try a level by size again without a new input.

## DONE 2026-12-28: only the pairs' part of Box Adj held smaller (experiment 155): neither build passes, nothing changes

**The question.** Reading pairs of inputs made the ratings wider, and on 2026-12-25 every rating was pulled in halfway for it.
Can the pairs' part alone be held smaller, the old four width settings back, and keep more of the gain? The owner,
2026-12-27, 11:45 PM: "Run handoff". Registered 11:48 PM before any result (82b5844), read at 11:50 PM, two test builds 12:00 to
2:28 AM. Record: `notes/DECISIONS.md`, "Experiment 155", its read and its result. Rows 155 and 155b of `experiments/runs.csv`,
sheet rows 166 and 167.

| build | within-season against `poly152`, all 30 | z | eras better | year over year against `est151a`, z | against `poly152`, z | verdict |
|---|---|---|---|---|---|---|
| the pairs at 0.9 | -0.024 | -4.67 | 3 of 3 | +2.12 | +6.39 | fails the year-over-year test |
| the pairs at 0.8 | -0.006 | -0.80 | 2 of 3 | +2.03 | +3.83 | fails both tests |

- **Why nothing:** a tenth off the pairs takes 0.003 off the regulars' spread, and the held-back games want the pairs a little
  larger than solved, 1.11. Loosening the four width settings with the pairs at full size gains more at the same
  year-over-year cost: about -0.030 where 0.9 gave -0.024, and -0.024 where 0.8 gave -0.006. So the halfway width of 2026-12-25
  stands, and a share of the pairs is not worth trying again.
- **A flaw in the rule, which decided nothing:** z +2 or under against `poly152` could hardly be passed by any wider build; the
  full-size pairs at the old widths read z +8.82 there on a change of 0.046. Next time, hold a wider build to `est151a` alone.
- **In the package, off:** `PriorSettings.product_share` 1.0, `--product-share` (555bf1c), carried by the saved boosters into
  `openrapm folds`. At 1.0 the rows are today's to the last digit, 1,238 tests pass, and the morning job's dry run of
  2026-12-28 ended clean at 2:51 AM, publishing nothing, 2027's line and early weights identical under the code before.
- **Worth keeping:** `scratch/2026-12-28_pairs_share/rate_saved.py` rates 30 seasons on a saved box-score prior in 12 minutes in
  place of 89, one thread, equal to the last digit: for any test of Box Adj that leaves the box-score prior alone.
  `build155.sh` then runs the chain with `SKIP_BUILD=1`; a whole build takes 75 minutes. `verdict155.py` reads the rule.
- **Side files safe to delete,** about 2.2 GB each: `outputs/prior_models_share155a.pkl`, `outputs/prior_models_share155b.pkl`.

## DONE 2026-12-27, read only: off-court plus-minus offered to Box Adj (experiment 154): none passes, the lean is not in the prior

**The question.** The Bias page's one steady lean: on games the ratings never saw, OpenRAPM rates a player whose team did well
with him on the bench too low, -0.34 per standard deviation over 30 seasons, z -7.1, every era. Can today's Box Adj use
off-court plus-minus to fix it? The owner, 2026-12-27: "go for it". Registered 5:33 PM before any result (9411ddf), run 5:35 to
5:41 PM from the per-player sums, nothing built. Record: `notes/DECISIONS.md`, "Experiment 154" and its result. Row 154 of
`experiments/runs.csv`, sheet row 165.

| arm | 1997-2006 | 2007-2016 | 2017-2026 | all 30 | z | seasons better | shuffled copy, z |
|---|---|---|---|---|---|---|---|
| alone, defense | +0.003 | +0.003 | +0.003 | +0.003 | +1.85 | 10 | -0.15 |
| with its pairs, defense | +0.003 | -0.007 | -0.008 | -0.004 | -1.48 | 16 | +0.92 |
| with its pairs, both ends | +0.013 | -0.018 | +0.000 | -0.002 | -0.23 | 17 | +1.84 |

- **Why nothing:** Box Adj's 60 inputs already carry 0.79 to 0.83 of off-court plus-minus's spread, every era and both ends,
  through his teammates' priors and his team's shooting with him off; the rest predicts nothing.
- **So the lean is not something a prior can fix.** It sits in what the season's games add, or in what the Bias read's free
  terms take out (team levels, home, playoffs, garbage time, margin, playing time). Not settled; no read registered.
- **Files.** `scratch/2026-12-27_offcourt/` (`offcourt.py build|score|read`, `run.sh`), `outputs/direct/offcourt154/`
  (sums of 4,030 columns a season, 3.9 GB: today's line, its pairs, the new columns and their shuffled copies),
  `outputs/csv/offcourt154.csv`. The build is 3 minutes, the scores 2: a template for any per-player input beside today's line.

## DONE 2026-12-27, read only: how hard each pair of inputs is held back in Box Adj (experiment 153): none passes, one strength stays

**The question.** Box Adj holds all 1,830 pairs of its inputs an end back equally hard, 3.2. Does holding some kinds of pairs
back harder predict better? The owner, 2026-12-27 about 5 PM: "begin handoff". Registered before any result (cc85db2),
run 5:07 to 5:15 PM from the saved sums, nothing built, no setting changed. Record: `notes/DECISIONS.md`, "Experiment 153"
and "Experiment 153: result". Row 153 of `experiments/runs.csv`, sheet row 164.

**The result**, each arm's setting chosen season by season, against one strength for all chosen the same way (-0.266
against the line, 1.8 in all 30 seasons):

| arm | 1997-2006 | 2007-2016 | 2017-2026 | all 30 | z | seasons better |
|---|---|---|---|---|---|---|
| by end | +0.002 | +0.008 | -0.002 | +0.003 | +0.35 | 12 |
| by kind | +0.004 | +0.001 | -0.046 | -0.014 | -0.89 | 16 |
| by input | -0.016 | -0.012 | -0.014 | -0.014 | -1.05 | 17 |

The rule asked for every era better, 0.02 or more, z -3 or lower. Two ties at -0.014, under what a test build could tell
from noise; the controls were not run, as the rule says. **Stopped here by the registered rule; the owner is told.**

**What is left open, not proposed:** by kind gains only in 2017-2026 (-0.046, z -1.71), holding a player's own pairs
lightest and the mixed pairs heaviest. Not a lead on this evidence.

**Files.** `scratch/2026-12-26_quiet_pairs/` (`start.py` the solve, `arms.py` the arms and `--read` the tables, `run.sh`
the low-priority runner), `outputs/direct/quiet153/`, `outputs/csv/quiet153.csv` and `quiet153_picks.csv`. Sums:
`outputs/second_prior/poly152_line`, 3.2 GB; 30 seasons x 95 settings took 8 minutes at 6 threads.

**The ranked list of 2026-12-26**, from which this was rank 2, is in that day's chat; its ranks 1, 3, 4 and 5 were new
inputs in pairs, narrowing only the pairs' part (experiment 155 above), the off-court lean (experiment 154 above) and big men rated
too low. The Power knot at 62.5% stays unless the owner says "drop it".

## PUBLISHED 2026-12-25, site commit 308eec4: experiment 152 adopted by the owner, about 7:04 PM ("Publish, switch morning job, write changelog line (simple)"): Box Adj reads every product of two of its inputs

- **Done:** the full build `product152`, the copy, the switch (ac51118), the defaults check, the dry run, the publish and the
  Changelog row "Box-adj now reads pairs of inputs together." (8dd1338). Every step and its reading: `notes/DECISIONS.md`,
  "Experiment 152: adopted and published". Row 152 of `experiments/runs.csv`, sheet row 163; the next experiment number is
  153, the next sheet row 164.
- **Its evidence, against `est151a`:** within-season -0.198, z -5.74, 23 of 30, better in every era (-0.205, -0.210, -0.178);
  year over year as built +0.021, z +0.68; the season so far -0.335 at 10%, -0.281 at 25%, -0.092 at 50%, the last a tie.  At
  the shipped width settings -0.235 within-season but +0.067, z +2.22, year over year, past its limit.
- **What changes:** the top-rated player in 5 of 31 seasons, the WOSA leader in 7; the 2025-26 top 20 are the same players.
- **The code is on GitHub's main**, d4f7693 at 8:32 PM (the owner: "yes push to github"), after `scripts/publish_check.sh`
  passed on a clone; GitHub's tests and the Pages build passed.
- **Done 1:44 AM, 2026-12-26** (the owner: "Do whatever you want just do all of it"): the Power page's weights refitted on
  `poly152_power_cut*`, six knots, every test day passing, and the Bias page's column on `poly152`; both files go live with the
  6 AM run of 2026-12-26. `notes/DECISIONS.md`, "Check 166 on experiment 152's build: result".
- **Live, checked 6:45 AM 2026-12-26:** the 6 AM run published 04aa854 at 6:21 AM, games through 2026-12-25; openrapm.com serves its
  Power file, equal to the six-knot weights' own, and its Bias file, built from `poly152`.
- **Waiting on the owner:** whether the Power knot at 62.5% stays. It passed the registered rule by 0.046 and helps in 2017-2026
  alone; it plays from half a season on, about the middle of January. To take it out: remove its entry from
  `params/power_forecast.json`.
- **Done 10:50 PM:** the noise control `noise_poly152`, -0.005 on the within-season test, z -0.71, 18 of 30; the
  chain's incumbent is `poly152`, its tables built again at the shipped width settings, and it.
- **To undo the publish:** tell the owner first. Then `git revert` ac51118, each `*_before_poly152*` file copied back under the
  lock, and the morning job run; the site's commits 308eec4 and 8dd1338 reverted on main.

## PUBLISHED 2026-12-18, main at 2f34499: aUSG on the Ratings page (the owner: "Put it as a column on the site, call it rUSG", then "Publish"; renamed aUSG 2026-12-19: "Change it to say aUSG (adjusted Usage, accounting for teammates. Includes assists.)")

- **What it is:** usage with four average teammates, one season's stints alone, no prior (`src/openrapm/usage.py`,
  `site_usage`): a play is x assists + (1 - x) assisted makes + unassisted attempts, misses included, + play-ending
  free-throw trips + turnovers, x = 0.33 (`usage.PASSER_SHARE`, check 171).  A column after WOSA, sortable, in both
  CSVs; 14,369 player-seasons, 2 without one.  DECISIONS.md, "Check: usage RAPM" and checks 170 and 171, has the
  numbers.
- **The morning job** writes it with the ratings files: `openrapm site --openrapm-decomposition` reads each season's
  stints and fits it, about 1.5 minutes for 31 seasons.  It needs the stints' usage counters, which every season now
  has (parsed again 2026-12-18, every old column identical); without them the field is left out.
- **The parser's new columns,** never read by the design: per lineup slot made field goals, assisted makes, assists,
  turnovers and play-ending trips (`USAGE_COUNTERS`), and who assisted whom (`PAIR_COLUMNS`).
- **Waiting on the owner:** a Changelog row, his wording (the hover text is his: "Adjusted Usage, accounting for
  teammates. Includes assists."); whether aUSG should read a
  dash under the season's median possessions, as WOSA does (Anthony Edwards 34.1 on 282 possessions sorts fourth
  in 2027).
- **The push carried** the ten commits before it that were not on main yet: the court factors check, est151a's
  handoff notes, the Bias column script.  GitHub's tests failed twice on the way, on check 170's torch test, which
  now skips without torch; green at 2f34499.

## PUBLISHED 2026-12-11, site commit 3aedf53 at 3:55 PM: experiment 151 adopted by the owner, about 10:01 AM ("Adopt and publish both (Recommended)"): height and weight out of every input, Box Adj on the estimate from the play-by-play counts

- **Done:** the full build `product151`, 10:13 AM to 3:01 PM; the copy, the switch (9c8ac5a), the defaults check,
  the dry run and the publish, 3:06 to 3:55 PM; openrapm.com served the new ratings byte for byte at 3:56 PM; the
  About page's three listing rows removed, 442d005.  Every step and its reading: `notes/DECISIONS.md`, "Result of
  the full build `product151`" and "Experiment 151: published".  A regular's total moves 0.069 at the median, 3 of 31
  top-rated players and 1 WOSA leader change.
- **Done 6:09 PM:** the noise control `noise_est151a`, -0.006 on the within-season test, z -0.87, 18 of 30; the
  chain's incumbent is `est151a` and it since 1c9f335, every test passing.
- **The owner's answers, about 4:15 PM:** the Changelog row "Removed height and weight from inputs; box-adj now
  estimates both from play-by-play.", live on main 8ddf8e8; the code pushed to GitHub's main, e22e643 at 4:12 PM,
  its tests and the Pages build passed; the Power page's weights and the Bias page's column redone tonight.
- **Tonight, from 4:18 PM:** `scratch/2026-12-10_body_estimate/tonight151.sh`, one process below normal priority,
  log `outputs/product151/tonight151.log`, markers in `outputs/product151/done/`: it waits for the noise control,
  runs `incumbent151.py` and commits, then the Bias page's column, about 1.25 hours, then the Power page's seven
  season-so-far fold sets and check 166, about 2 hours.  Registered in `notes/DECISIONS.md`, "Experiment 151: the
  Bias page's game-results column and the Power page's weights on the new build".  Both params files go live with
  the next 6 AM run; check 166 writes the Power weights only if its rule holds.  Then: report both to the owner.
- **To undo the publish:** tell the owner first.  Then `git revert` 9c8ac5a, each `*_before_est151*` file and
  `outputs/season_panel_before_est151.parquet` copied back under the lock, `outputs/body_estimate.json` removed, and
  the morning job run; the site's commits 3aedf53 and 442d005 reverted on main.
- **Later:** a fix for a season's first tenth, where the estimate did worse than none in 7 of 9 seasons, tested before
  October 2027.
- **The season so far**, `notes/DECISIONS.md`, "Experiment 151: the season so far, results"; the results sheet's
  tab "Season so far".  Against the removal, 2018-2026: 10% +0.063, worse in 7 of 9 seasons; 25% -0.141, better in
  8 of 9, 73% of the removal's cost back, level with today's; 50% -0.068, 36% back.  2026-27 stood at 28.8% of its
  regular season this morning.  Run by `scratch/2026-12-10_body_estimate/sofar151.sh`.

- **The record:** `notes/DECISIONS.md`, "Experiment 151", ending "Experiment 151: results".  Code 617e868, off by
  default: the morning job and the shipped build read none of it.  Row 151 of `experiments/runs.csv`, sheet row 162
  of "OpenRAPM experiments"; the next experiment number is 152, the next sheet row 163.  The detailed tables are in
  the Google Sheet "Height and weight estimate: results, 2026-12-11".
- **The result:** `est151a`, Box Adj reading `height_in_from_stats` and `weight_lb_from_stats`, beats the removal
  `oncourt150` within-season by -0.058, standard error 0.020, in every era (-0.058, -0.059, -0.057), its shuffled
  copy +0.003: 93% of the removal's cost back, level with today's `wing149` (+0.004).  Year over year at matched
  width -0.097, all of the removal's cost back.  `est151p`, the box-score prior reading them, +0.004: nothing.
- **The eye check:** the 2026 top 20 swaps one name, Ty Jerome, 688 offensive possessions, from 13th to 21st: his
  counts read him 8.4 inches below the season's mean height, listed 1.6 below.  The top-rated player changes in 5 of
  30 seasons, 3 of them near ties the noise control flips too.
- **Not run:** `est151a`'s season so far, where the removal cost most (+0.16 to +0.19) and where the estimate reads
  the fewest games.  Offered with the report as the first step: about 1 hour as one low-priority process.
- **On adoption:** step 3 of the approved plan with Box Adj's list
  `context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred`, the box-score prior's
  `hustle_no_three_pct_self_creation_no_body` and `panel_body_estimate: true`.  The season in progress gets its own
  line, fitted on 1997-2025, wherever a panel is built under the key (`data.panel.with_body_estimate`); the
  season-so-far panel needs nothing, since the box-score prior reads neither the listings nor the estimate and the
  published one is the test build's on every other column.  One publish carries experiment 150's removal and the
  estimate.

## DECIDED 2026-12-10, about 10:34 PM: experiment 150, height and weight out of the box-score prior and Box Adj; the owner held the removal for the estimate, experiment 151 above

- **The record:** `notes/DECISIONS.md`, "Experiment 150", ending "Results, read 2026-12-10".  Row 150 of
  `experiments/runs.csv`, sheet row 161; the next experiment number is 151, the next sheet row 162.  The detailed
  tables are in the Google Sheet "Height and weight out: results, 2026-12-10".  The new lists are off by default
  (0f0d298): the shipped build and the morning job still read height and weight.
- **The cost of the ruling:** within-season +0.062, standard error 0.022, worse in every era (+0.059, +0.014,
  +0.114), the noise control -0.012; year over year +0.096 at matched width; the season so far +0.16 to +0.19 at 10%,
  25% and 50%.  The top-rated player changes in 3 of 30 seasons, as many as in the noise control; each top 20 swaps
  one name; regulars of 6'10" or taller lose 0.11 on defense.
- **The stand-ins' screen**, on saved sums, not a build: the estimate `height_in_from_stats` and
  `weight_lb_from_stats` in Box Adj -0.064, every era, 23 of 30 seasons, its shuffled copy 0.000.  The 38
  play-by-play counts as a group gain more over 30 seasons but lose in 2017-2026.
- **On "hold":** step 2 of the approved plan.  Put the estimate where `add_over_expected` is, `data/panel.py`, so
  each fold rebuilds it from its fit games, its formula fitted by the box-score prior's five player groups over
  finished seasons, never on the season in progress; `screen150.py` holds the strict cross-fit to copy.  Then the
  estimate in the box-score prior beside the same in Box Adj, each with a shuffled copy, on the removal's lists.
  Register it in `DECISIONS.md` before any result.  Measured at one process: a base rating of 30 seasons 80 minutes,
  its folds 34, a line 17, the chain 131.
- **On "publish now":** step 3 of the approved plan, as written there.
- **Fixed 2026-12-11, after 7:30 AM:** the chain's readings 151, 63 and 66 printed nothing from 2026-12-09 because
  line 46 of `scripts/experiment_chain.sh` had no space before a `#` and its apostrophe swallowed the `reading`
  function (`DECISIONS.md`, "The chain's silent readings").  Two spaces now stand before the `#`, and
  `tests/test_daily_lock.py` runs the chain dry on a copy, python replaced by echo, so a swallowed line fails a test.

## PUBLISHED 2026-12-09, site commit 40a2e2f: the two wing-defense inputs in Box Adj (experiment 149), adopted by the owner that afternoon ("Adopt and publish (Recommended)"); nothing left; the code is on GitHub's main at a7e605c since 7:08 PM (branch `bugfix-pass-2026-10-22`)

- **The adoption, done** (`notes/DECISIONS.md`, "Experiment 149: adopted", with "The switch", "The tables", "The
  checks" and "Published"):
  1. 387f4b9: the switch (`scratch/2026-12-08_wing_defense/switch149.py`), every test and the lint check.
  2. 012f2a7: the six published files joined under the lock (`copy149.sh`): the rows of 2017-18 on are
     `product149`'s, the seasons before keep the published rows; the files before are `*_before_wing149*`.  The
     standard errors of 2018 to 2026 made again from `wing149_k10`.
  3. `check149_defaults.sh`: 2027 and 2024, each built alone on the shipped settings, are the full build's rows,
     largest difference 0.
  4. The morning job as a dry run, 4:11 to 4:29 PM: "built, not published"; its ratings file for the site checked
     against the published table and the file the site showed (`site_check149.py`).
  5. The morning job for real, 4:30 to 4:45 PM: site commit 40a2e2f, and openrapm.com served that commit's files
     byte for byte at 4:46 PM.  Every morning's job now rates 2026-27 with the two inputs.
- **Done after the publish:** the noise control `noise_wing149` (`scratch/2026-12-08_wing_defense/
  noise_wing149.sh`, one process below normal priority, log `outputs/noise_wing149_chain.log`): -0.012 on the
  within-season test, z -1.40, 17 of 30 seasons, by era -0.031, -0.010, +0.004; the chain names `wing149` and it
  (`scratch/2026-12-08_wing_defense/incumbent149.py`).
- **The owner's answers to the report of the publish** (2026-12-09, between 4:52 and 5:14 PM, through the question
  tool): **"Push code to GitHub (Recommended)"**, alone of the three follow-ups offered, and for the Changelog row
  **"Same words as November"**.  The row is live: "Box-adj now reads two more defensive inputs.", 2026-12-09, main
  6e72670.  **The code push is done**: main a7e605c, 7:08 PM on 2026-12-09, GitHub's tests and the Pages build passed.  As
  it was done: "Publishing" below, `git fetch origin main && git merge --no-ff origin/main`, `bash
  scripts/publish_check.sh`, `git push origin HEAD:main`, then GitHub's tests.  No merge while a build runs.
- **Offered on 2026-12-09 and not picked, so they wait:** a refit of the Power table's weights (check 166 names
  `fade141`'s seven season-so-far fold sets, deleted 2026-11-16; the new build has `wing149_cut10`, `25` and `50`)
  and the refresh of the Bias page's game-results column, next.
- **The Bias page's game-results column still describes `rd143`.**  `params/bias_held_back.json` is fixed until the
  next build is adopted (`commands/site.py`, "the bias page"); the log of every site step says "held-back games of
  2017 to 2026, build rd143".  Its refresh: `scratch/2026-11-23_synergy/extract.py` on `wing149`'s folds, then
  `heldback_lean.py` and `write_params.py --build=wing149` of `scratch/2026-11-24_bias_heldback/`, with no build
  running.  Whatever that file holds is published by the next morning's job, so the refresh was put to the owner
  first (2026-12-09, in the report of the publish): he did not pick it.
- **To undo the publish:** tell the owner first.  Then `git revert` 387f4b9, each `*_before_wing149*` file copied
  back over its published file under the lock (the standard errors' file too), and the morning job run again.

- **The request** (the owner, 2026-12-08): "discover and solve (if applicable) the 'wing defense' problem ... fully
  research all the threads on this - find what's true, what's not true, and adversarially validate your findings".
  His answers through the question tool: describe an assignment by `attackers_guarded_self_creation_per100` ahead of
  `top_self_creator_guarded_share` ("self creation is i think the bigger signal"); "investigate all threads! i don't
  believe one way or the other."; the test cases are, for each season, the defender who guards the opponent's top
  self-creator in the playoffs for each team that won a round, eight a season.
- **What it found** (every number in `notes/DECISIONS.md`, the sections "The wing defense problem", the last one
  "two adversarial reviews ..." with "What the study says, corrected"; 2018-2026 unless a line says 30 seasons):
  - Stoppers are rated a little too low on defense: +0.15 to +0.23 points per 100 for each standard deviation harder
    the cover, on the target the defense rating is fitted to, 8 or 9 of 9 seasons.  Against the average player the
    top fifth of perimeter defenders is +0.21; the bottom two fifths are -0.50 and -0.68; big men +0.47.  The larger
    errors are the easy covers rated too high and the big men too low.
  - Not lost steals and blocks: the assignment adds steals, deflections and contested shots, and blocks do not fall.
  - With a stopper on the floor opponents make fewer threes than the shooters' percentages say (+0.30 for the top
    fifth, 9 of 9, and with last season's cover); the defense target takes three quarters of that out by design.
    With big men on the floor they make more (30 of 30 seasons for height).  Open question for the owner, about the
    three-point pricing.
  - Nothing extra for the playoffs or late.  **The 30-season playoff result is withdrawn**: +0.87 as scored is +0.45
    on the defense target and +0.16 with every opponent three at the shooter's rate.
  - The owner's 72 test cases do not show the under-rating (-0.28 with a standard error of 0.26) and no split says
    why.
  - A screen of the fix (harder cover as a defense input of Box Adj, 2018 on): -0.065 on the within-season test,
    z -2.25, 6 of 9 seasons; about a third of what experiment 143's two inputs built to.
- **The measurement trap it added** (`DECISIONS.md`, "The measurement traps", the last one): a held-back read scored
  on the points as scored reads the three-point pricing as a rating error.  Split the miss with `add_parts` of
  `36_own_target.py` and state the rule on the target the rating is fitted to.
- **The question put to the owner** at the end of the session, through the question tool: test the input in a real
  build, look at the three-point pricing first, or leave the ratings as they are.  **He picked none of the three.
  His answer, in his words:** "how do you know who is guarding whom here? that could open up a world of (potentially
  more than 0.2 in magnitude) possibilities".  It is a question, not a go for a build; nothing is built.
- **What was answered** (`DECISIONS.md`, "where 'who guards whom' comes from and how good it is", 1:54 PM; the
  sheet's ninth tab "Who guards whom"): the league's per-game matchup tables, 11,503 games of 2018-2026, the pairing
  from its camera tracking (its release of October 2025: the matchups that maximize total team pressure); one
  defender for each attacker and a possession split by time in every season; one change of counting in 2024-25;
  assignment repeats at 0.92 between halves of a season and 0.83 into the next season; game totals only, no clock,
  no switches or help.  Every use so far was WHO he guards (check 149, experiment 120, today's screen); WHAT the
  attacker did against him has never been looked at.
- **The second question put to him**, through the question tool: read his matchup results (what his attackers
  score, shoot and turn over against him less what the same attackers do against other defenders; about an hour,
  nothing built), build the harder-cover input, look at the three-point pricing, or stop.
- **His answer, in the tool's words:** "Read matchup results (Recommended)".  That is his word for the read
  alone: read-only, nothing built, no rating changed, nothing pushed.  Its rules are registered in
  `DECISIONS.md`, "what his attackers do against him, registered" (2:07 PM, before any result) and "an addition
  before any lean" (2:18 PM): the traits from each fold's fit games (`41_matchup_results.py`), their lean on the
  held-back games on the defense rating's own target (`42_results_lean.py`), and the direct screen as inputs of
  Box Adj (`43_results_screen.py`).
- **What the read found** (`DECISIONS.md`, "what his attackers do against him, results", 2:51 PM; the sheet's
  tenth tab "Matchup results"):
  - The league credits a matchup possession by time and a shot, point or turnover whole to the defender on the
    attacker at that moment (`44_event_credit.py`).  So every trait is built twice: at the event, as the rows hold
    it, and by time, the attacker's whole game spread over his defenders by matchup possessions.
  - Points and shots taken away are not something the ratings miss.  At the event they repeat "big men are rated
    too low"; by time points read -0.035; among the perimeter defenders nothing is established either way.
  - One primary of six is found: `matchup_turnovers_forced_per100` at the event, +0.190 over all players and +0.223
    among the perimeter defenders (8 of 9 seasons, 3.1 from the shuffled copies).  It stands beside steals,
    assignment, the box score and the shots charged to him, has no three-point part among the perimeter defenders,
    reads 0 on the offense end, and last season's trait gives +0.247 and +0.190 in 8 of 8 seasons
    (`49_perimeter_joint.py`).  Top fifth of perimeter defenders +0.41 against the middle fifth.  By time it reads
    -0.002 over all players and +0.107 among the perimeter defenders (7 of 9 seasons, 1.3 from the shuffled
    copies): not established.  The weakest fit among the perimeter defenders, every rival beside it and the ratings
    at their own width, is +0.164 in 6 of 9 seasons, under 2 standard errors.
  - The screen: turnovers forced at the event alone -0.021 (z -1.31, 6 of 9), a tie; with assignment -0.085
    (z -3.00, 7 of 9, -3.20 against shuffled), the one go of 46 lists, about half of what experiment 143's two
    inputs gave over the same seasons.
- **The third question put to him**, through the question tool: test harder cover and turnovers forced together in
  a real build (experiment 147), look at the three-point pricing first, or stop.  **His answer, in the tool's
  words:** "Test both inputs (Recommended)".  That is his word for the test build, one low-priority run, and for the
  product build tonight if and only if it wins by the rule registered beforehand; adoption and publishing stay his.
- **Experiment 147** (`DECISIONS.md`, "Experiment 147", registered 3:28 PM before any result, with the rule and what
  follows a win decided beforehand).  The new list `context_types_no_age_team_zones_defence_only_matchups_centred`
  is the shipped 58 inputs an end plus `second_prior.MATCHUP_DEFENCE` on the defense end:
  `attackers_guarded_self_creation_over_faced_per100` and `matchup_turnovers_forced_per100`, both built by
  `data/matchups.matchup_defence_inputs` from the per-game matchup box scores of the games a rating reads, 0 before
  2018 and on the offense end.  Off by default: the shipped setting reads neither.  The 2018-2026 matchup files are
  copied into `data/raw/dashboards/matchups/games/`; from tomorrow the morning job's panel fills the eight matchup
  columns of experiment 120 for those seasons again, which no shipped feature reads.
  - Checked before the run: the package's two inputs against the values the study screened, all 108 folds of
    2018-2026, largest gap 1.6e-14 (`47_package_inputs_check.py`); 1,184 tests pass.
  - **The test build, done 6:27 PM** (`scratch/2026-12-08_wing_defense/build147.sh`, 3:52 to 6:27 PM;
    `DECISIONS.md`, "Experiment 147, the test build: result"; row 147 of `experiments/runs.csv`, row 156 of the
    experiment sheet, verdict Pending).  Within-season against `rd143`: 2018-2026 -0.110, 4.49 standard errors, 8 of
    9 seasons; by era 1997-2006 -0.004, 2007-2016 +0.008, 2017-2026 -0.100 at z -4.16, the noise control -0.031,
    -0.010 and +0.004.  Every condition of the registered rule holds.  Year over year +0.007, z +0.82, 25 of 56, and
    +0.002 at matched width: it passes and gains nothing.  On the 16 readings whose predicting ratings are of 2018
    on, team-game +0.040 at a nominal 1.9 standard errors where the noise control reads -0.025, and stint -0.026
    (`yoy147.py`, a look after the result).  The study's held-back leans on the new ratings (`lean147.py`): harder
    cover +0.162 to +0.020, turnovers forced +0.190 to +0.094.  2026's top 20 are the same players, the first seven
    in order, nobody moves 0.5; one season's top-rated player changes, 2020, Harden over Antetokounmpo by 0.15 from
    0.01 behind.
  - **A flaw found after the result: seasons before 2018 move** (`DECISIONS.md`, "Seasons before 2018 move, and the
    owner was told they could not").  123 of 6,845 regulars of 1997-2017 move 0.1 or more on defense, 121 of them in
    2012-2017, the largest 0.26 (Tony Allen 2015 -0.20), because a rated season's line is fitted on the other seasons
    and takes the weights that moved to sit beside the two inputs without having the inputs.  The within-season test
    does not see it (1997-2017 +0.001).  The first build, `wing147`, is not to be adopted.
  - **The question put to the owner at 7 PM**, through the question tool: which version to build for his verdict.
    Both inputs with seasons before 2018 untouched (recommended, about 7 hours, the running build stopped since the
    repair replaces it); harder cover alone with the same repair; both inputs as built; or leave both off.  **His
    answer, in the tool's words: "Both inputs, pre-2018 untouched (Recommended)".**  That is his word for stopping
    the first product build, the repair, the rebuild and its product build tonight; adoption, publishing and any
    push stay his.
  - **The first product build was stopped** about 7 PM on that word, its python children too
    (`outputs/wing147/product147.log`'s last line).  Its tenth folds `wing147_k10` are unfinished and not used; its
    early-column sums `wing147_so_far` hold no weights and are used by the rebuild.
  - **The repair, built** (`DECISIONS.md`, "Experiment 147, the rebuild", registered 7:14 PM):
    `second_prior.missing_columns` leaves a `MATCHUP_DEFENCE` input out of a rated season's solve when the season's
    own sums show no spread in it; `rating_line.coefficients`, `first_stage` and `every_weight` take the columns as
    `left_out`.  A list without the two inputs leaves nothing out, so the shipped line and the morning job are
    untouched; the season in progress keeps both inputs.  On the stored sums (`repair147_check.py`) a season before
    2018 gets today's line to 1.9e-13 and a season from 2018 on the first build's exactly.
  - **The rebuild, running since 7:16 PM** (`scratch/2026-12-08_wing_defense/build147b.sh`, commit b8728cf): log
    `outputs/wing147/driver_b.log`, the chain's `outputs/wing147b_chain.log`, markers `outputs/wing147/done/b_*`.
    Two processes at once, since free memory held two when it started (other programs held about 15 GB).  Its steps:
    the chain as `wing147b` (to about 8:40 PM), the box-score prior against the incumbent's build, the
    year-over-year test at matched width, step 4 on the incumbent's folds (`wing147b_incmult`), the reading, the
    gate (`gate147b.py`, about 8:50 PM), and only if the gate passes the tenth folds `wing147b_k10` (about 2 hours
    at two processes) and the full build `product147b` (`outputs/build_product147b.log`, one process, 3 hours, to
    about 1:45 AM).  The preflight passed at 7:16 PM (`outputs/wing147/preflight_b.log`): 2015 rated alone with the
    repair gives the incumbent's step-3 table to 2.9e-13, and the incumbent's step 3 through today's step 4 and swap
    step gives its table exactly.  If it stopped, start it again with `nohup bash
    scratch/2026-12-08_wing_defense/build147b.sh > /dev/null 2>&1 &`: finished steps are skipped, the chain goes on
    with REUSE=1, and the product build is not started after 1:15 AM.  Do not edit `src/`,
    `scripts/experiment_chain.sh` or `build147b.sh` while it runs.
  - **The rebuild's test build, done 8:31 PM, every registered condition holds** (`DECISIONS.md`, "Experiment 147,
    the rebuild: result of the test build"; rows 147 and 147b of `experiments/runs.csv`, sheet rows 156 and 157).
    Within-season against `rd143`: 2018-2026 -0.108, 4.39 standard errors, 8 of 9 seasons; 1997-2006 0.000,
    2007-2016 +0.001.  Seasons before 2018 against today's table: identical through 2012, the largest move of a
    regular in 2013-2017 0.009, all of it step 4; with step 4 on the incumbent's folds every one is today's rating
    to 7e-13.  Year over year passes the registered line, z +1.54 as built and +1.91 at matched width, and gains
    nothing: on the 16 readings whose predicting ratings are of 2018 on, team-game +0.038 with 6 of 16 better and
    stint -0.028 with 11 of 16 better, where a rebuild with nothing changed reads 0.025 to 0.041; the other 40
    readings cannot move, so counts over 56 mean nothing.  The rough split puts the team-game softness with
    turnovers forced, not harder cover.  2026's top 20 are the same players, the first seven in order, nobody moves
    0.5; one season's top-rated player changes, 2020, Harden over Antetokounmpo.  **The gate script had left the
    year-over-year condition out**; it was read by hand at 8:32 PM, holds, and is in `gate147b.py` since.
  - **The product build was STOPPED at 8:51:56 PM at the owner's word** (typed about 8:50 PM: "we should have
    tested this in the prior first. whatever you have done, we need to test vs doin in prior vs box adj. so if that
    means you stop what you're doing, stop. you figure out how you're going to test.").  The driver and the six
    python processes of the tenth folds `wing147b_k10` were stopped; the folds written so far are on disk and
    `nohup bash scratch/2026-12-08_wing_defense/build147b.sh > /dev/null 2>&1 &` goes on from its markers (b_k10 and
    b_product are not done) if the full build is wanted again.  It is not to be restarted without his word.
  - **Experiment 148, the same two inputs in the box-score prior, built 9:24 to 10:31 PM** (`DECISIONS.md`,
    "Experiment 148", registered 9:14 PM with the readings and the rule; commits c927fce and 7f215a2).  The panel
    has four new columns, the two inputs and each shuffled among the season's players, filled only under the config
    key `panel_matchup_defence`, which `config.yaml` does not set, so the shipped panel and the morning job only gain
    four empty columns (`features.MATCHUP_DEFENCE_GAME_INPUTS`, `MATCHUP_DEFENCE_PLACEBO`,
    `data/panel._add_matchup_defence`).  Side panels in `outputs/prior148/`, built with
    `scratch/2026-12-08_wing_defense/config_prior148_panel.yaml` and checked by `panelcheck148.py`: every older
    column equal to the shipped panels' and the two inputs equal to Box Adj's own read, each season 2018-2026.  The
    driver `build148.sh` (log `outputs/prior148/driver.log`, markers `outputs/prior148/done/`): a preflight, 2019
    rated alone under the side config on the shipped lists must be the incumbent's rows; then the prior arm
    `prior148` (feature set `hustle_no_three_pct_self_creation_matchup_defence`) and its control `prior148p` (the two
    inputs shuffled), each rated 2018-2026 with its own boosters, the seasons before 2018 today's rows and fold files
    (`stitch148.py`), its own folds of 2018-2026, step 4, the swap step and checks 151, 63 and 66; then the prior arm
    against its control and against the Box Adj arm `wing147b`, the 16 year-over-year readings, the leaders, the
    study's leans, and `read148.py`, which prints every registered reading.  Restart with `nohup bash
    scratch/2026-12-08_wing_defense/build148.sh > /dev/null 2>&1 &`; finished steps are skipped.  Box Adj's line stays
    `rd143_line` in the prior arm: if the prior reads the inputs, the line refit on the arm's folds is the next
    build, and inputs in both places a third arm, both proposed and not run unasked.
  - **Its result: the box-score prior does not use the two inputs, and Box Adj wins head to head** (`DECISIONS.md`,
    "Experiment 148", "Result"; rows 148 and 148p of `experiments/runs.csv`, sheet rows 158 and 159).  Within-season against `rd143`, 2018-2026: the Box Adj arm
    `wing147b` -0.108 at 4.39 standard errors, 8 of 9 seasons; the prior arm `prior148` -0.007 at 1.13, 5 of 9; its
    shuffled control `prior148p` -0.003; a rebuild with nothing changed, `noise_rd143`, +0.002.  The prior arm less
    its control is -0.004 at 1.76 standard errors, under the registered 2, so "the prior reads the inputs" is not
    shown.  Head to head the prior arm less the Box Adj arm is +0.101 at 4.38, Box Adj better in 8 of 9 seasons,
    2025-26 the exception.  Year over year gains nothing in either arm.  The study's held-back leans stay where they
    were in the prior arm (harder cover 0.151 against 0.162 today; 0.020 in the Box Adj arm).  A regular moves a
    median 0.019 on defense in the prior arm and in its control alike (the two sets of moves correlate 0.945),
    0.092 in the Box Adj arm.  2026's top 20 are the same 20 players in every arm.
  - **Why** (`importance148.py`, `probe148.py`; in the record "Why, from the built boosters" and the follow-up read
    registered 10:02 PM): the two inputs hold 0.30% and 0.10% of the defensive boosters' gain, the six hustle
    inputs 0.05% to 1.4%, steals and blocks and their sum 56%.  The prior's label is the player's career RAPM on
    defense on every row of his, as points allowed, so better is below 0; the registration described both wrongly
    and the result says so.  On rows that hold the inputs, harder cover goes with a label 0.12 to 0.24 better a
    standard deviation beyond the booster's prediction in the three seasons read (2019, 2022, 2025); turnovers
    forced adds little there beside steals and deflections.  The signal is in the label and the booster as it is
    set does not pick it up.  It is not a reading of what carries from one season to the next.
  - **A flaw found in both arms, to repair before any full build**: `matchups._bin_targets` pads a player with few
    matchup possessions toward his group's raw average, which is a handful of plays, with nothing pulling the
    group toward the league as `box_rates.bin_targets` has had since experiment 127.  2018-19: the 17 players with
    20 or fewer defensive possessions sit at +4.7 turnovers forced per 100, where a regular's standard deviation is
    0.44.  In the Box Adj arm 45 of the 443 player-seasons under 100 defensive possessions rise 0.5 or more on
    defense, the largest +2.11.  Repaired on 2026-12-09 behind a config key that `config.yaml` does not set (the
    next bullet); the two arms built on 2026-12-08 hold the flaw.
  - **His answer, 2026-12-09 about 7:50 AM, through the question tool: "Box Adj, repaired (Recommended)".**  That is
    his word for the repair and one low-priority test build, nothing more.  **Experiment 149** (`DECISIONS.md`,
    "Experiment 149", registered 7:58 AM with five readings and the rule).  The repair is in `data/matchups.py`
    behind the config key `matchup_defence_few_possessions` (`as_counted`, unset in `config.yaml`, is experiment 147
    as built; `padded` is the repair): a possession bin's average is padded toward the season's before it serves as
    a target (`box_rates.group_k`, `padded_bin_targets`, experiment 127's method), and harder cover is padded as
    turnovers forced is (`guarded_over_faced`, an average over his games; `second_prior.faced_self_creation` takes
    `by_game`).  Commit 55abf60, four tests, the whole suite passing.  Reading 1, the inputs themselves
    (`inputs149.py`, `outputs/wing149/inputs149.log`): the rule holds in 9 of 9 seasons on both counts; a regular's
    harder cover moves up to 0.37 of his standard deviations in 2018-19, more than the 0.25 expected, worth 0.06 on
    defense.  **The test build `wing149`** ran from `scratch/2026-12-08_wing_defense/build149.sh` under the side
    config `config_wing149.yaml` (config.yaml plus the one key), 2026-12-09 8:14 to 9:22 AM, one process below normal
    priority, no step failed: a preflight with the key unset (2019 rated alone on `wing147_line` is `wing147b`'s
    rows, largest gap 0), the line `wing149_line` on the padded inputs and its check (`line149_check.py`), 2018-2026
    rated with it, the seasons before 2018 today's rows and fold files (`stitch148.py`; `wing147b`'s are today's to
    6e-13), its own folds, step 4, the swap step, checks 151, 63 and 66, and `read149.py`, which prints readings 2 to
    5.  Log `outputs/wing149/driver.log`, markers `outputs/wing149/done/`.  The three commands that make the two
    inputs (`second-prior`, `rate`, `folds`) must run under the side config, or the line fitted on padded inputs is
    applied to inputs as counted; `read149.py` opens with a check of it.
  - **Its result: every registered reading holds, and the repair neither costs nor adds on the within-season test**
    (`DECISIONS.md`, "Result of the test build `wing149`"; row 149 of `experiments/runs.csv`, sheet row 160; the
    next experiment number is 150, the next sheet row 161).  Within-season against `rd143`, 2018-2026: -0.106 at
    5.17 standard errors, 9 of 9 seasons (`wing147b` -0.108 at 4.39, 8 of 9); the repaired build less the one
    before +0.003 at 0.37 standard errors, 5 seasons better and 4 worse.  Of the 443 player-seasons under 100
    defensive possessions, 48 moved 0.5 or more on defense before the repair and none does now, the largest +0.32;
    McCall of 2018-19 goes from +2.11 to +0.12.  A regular's defense rating is within 0.10 of `wing147b`'s, median
    0.011; 2026's top 20 are the same 20 players, the first seven in today's order.  Year over year as before the
    repair: the guard holds (z +1.47 over the 56 readings, +1.70 at matched width) and nothing is gained.  The
    study's held-back leans: harder cover 0.162 today, 0.016 repaired; turnovers forced 0.190 today, 0.117 repaired
    against 0.094 before the repair, a steady 0.02 more left in 9 of 9 seasons, not explained (the line's weight on
    turnovers forced is a fifth smaller on the padded input).
  - **The full build, done 2:02 PM on 2026-12-09** (the owner, about 9:55 AM, through the question tool: "Run the
    full build (Recommended)", the option that read "One low-priority run on your machine, about 5 hours.  Nothing
    is published or adopted.  Afterward you get every season's top-rated player and WOSA leader beside the published
    ones, and the adopt-or-not call is yours.").  `scratch/2026-12-08_wing_defense/product149.sh`, 10:14 AM to 2:02
    PM, one process below normal priority, every command that makes the two inputs under the side config; log
    `outputs/wing149/product149.log`, markers in `outputs/wing149/done/`, no step failed.  Its tables are
    `outputs/season_ratings_product149{,_step3,_step4,_regular}.parquet`, its folds `wing149_early`,
    `wing149_within` and `wing149_k10`, its early-column sums `wing149_so_far`, its line `wing149_line`.  The
    published tables as they stood at 10:10 AM are copied to `outputs/wing149/published_at_start/`; the comparison
    is `leaders149.py`, `outputs/wing149/leaders149.log` and `outputs/csv/moves149_product.csv`.
  - **Its result: every registered reading holds** (`DECISIONS.md`, "Result of the full build `product149`").
    Seasons through 2012-13 are the published rows to the last digit and 2013-14 to 2016-17 move 0.013 at most, at
    step 4 alone.  The top-rated player and the WOSA leader are the same player in all 31 seasons; the largest
    moves of a leader are 2025-26's, Wembanyama 9.70 to 9.42 and Jokić's WOSA 14.21 to 13.82.  The 3,321 regulars of
    2017-18 to 2025-26 move a median 0.096 on defense, 0.587 at most, seven at 0.5 or more, all up (Dort 2019-20,
    Vince Williams Jr. and Wells 2024-25, Camara and Strus 2025-26, Castle both seasons); offense 0.050 at most;
    the move correlates 0.969 with the test build's.  None of the 518 player-seasons under 100 defensive
    possessions moves 0.5, the largest 0.33.  2025-26's top 20: the first nine in order, Ajay Mitchell in for Duren,
    nobody moves 0.5.  2026-27 so far: the first eight the same players, Caruso and Franz Wagner in for Sharpe and
    Avdija, Caruso 2.77 to 3.36.  Both inputs count as a player's own numbers (`second_prior.box_score_positions`),
    so the move shows in the Detail view's Box score column, not in Box Adj.
  - **The season so far, read 2:12 to 2:38 PM** (`DECISIONS.md`, "The season so far, a reading added before the
    verdict is asked", registered 2:11 PM, and "Result of the season so far";
    `scratch/2026-12-08_wing_defense/early149.sh`, logs `outputs/wing149/early149*.log`, folds `wing149_cutNN` and
    `rd143_cutNN`, scores `outputs/csv/wowy_wing149_cutNN*.csv`).  Each season of 2018-2026 rated from its first
    10%, 25% and 50% as the site rates a season in progress and scored on the rest, one fold a season, the two
    inputs less today's: -0.250 with 9 of 9 seasons better, -0.152 with 8 of 9, -0.200 with 8 of 9, against -0.106
    for whole seasons; a rebuild with nothing changed reads -0.006 and -0.023 at 10% and 25%.  Today's side rebuilt
    is the December 2 arm's error in every season (`early149_same.py`; a players file written today holds twelve
    columns the December 2 files do not hold the same way, none read by the published build).  Lower at every
    share, so nothing argues against rating the season in progress with the inputs; that the gain is larger early
    than late is not claimed.
  - **What the full build is not**: a new test of accuracy.  The two tests score the test setting's tables; the
    full build shows the ratings and WOSA that would be published.  The evidence of accuracy is the test build's
    -0.106 within-season over 2018-2026, 9 of 9 seasons, and the season so far above; year over year nothing is
    gained and the registered guard holds.
  - **The question put to the owner**, through the question tool, once the write-up was done: adopt and publish
    the two inputs, or leave them out.  **His answer, 2026-12-09 between 2:54 and 3:38 PM: "Adopt and publish
    (Recommended)"**, the option that read "The site shows the new ratings and WOSA from 2017-18 on, and each
    morning's update rates 2026-27 with the two inputs.  Seasons before 2017-18 keep today's numbers.  The Changelog
    wording stays yours."  Done as the list at the top of this section says.  The stopped build `product147b`
    predates the repair and is not used.
  - **Proposed and not run**: harder cover alone in Box Adj; the two inputs in both places; a box-score prior that
    can read a recent-only input; the six hustle inputs screened as Box Adj inputs; Box Adj's line refit beside the
    changed prior.  An option's time estimate is a duration, never a clock time: he answered a "tonight, done by
    about 1:00 AM" option at 7:50 AM the next morning.
  - **A side effect to know**: the shipped panels' eight per-game matchup inputs of experiment 120
    (`features.MATCHUP_GAME_INPUTS`) are all missing, since the matchup files were lost on 2026-11-16 and came back
    to `data/raw` on 2026-12-08 after the morning's panel build.  The morning job of 2026-12-09 reads them again for
    2018-2027, about 5 seconds more a season; the side panel's build read every finished season's files without a
    missing game.  No shipped list reads the eight.
  - **What "untouched" covers, and what it does not**: Box Adj and step 3 of every season before 2018 are today's.
    Step 4 fits a season's multipliers on its eight nearest fold seasons, so in the test setting rated 2013-2017 and
    in the product setting rated 2014-2017 read folds of 2018 on, which hold the two inputs, and can still move a
    little.  The gate measures it.  The owner was told "they equal today's ratings exactly": the comparison of
    leaders kept, and the adoption of 2026-12-09 keeps, the published rows of the seasons before 2018
    (`copy149.py`).  A later full rebuild gives the same only once step 4 reads, for a rated season without the
    inputs, the incumbent's folds; that change to `openrapm shrink` and `openrapm build` is NOT made, so a full build
    that writes `product` moves 2014 to 2017 by up to 0.013 unless their rows are held again ("What ships", the
    paragraph under the table).
  - **Before the verdict** every season's top-rated player and WOSA leader of the product tables were compared with
    the published ones (`leaders149.py`, recorded under the experiment): the same player in all 31 seasons.  A
    season in progress needs the matchup files each morning, which the morning job fetches (`openrapm data
    matchup-games`); a game the league has not posted a file for is left out of the two inputs and asked for again
    the next morning.
  - **The result's scripts**, all in `scratch/2026-12-08_wing_defense/`: `read147.py` applies the registered rule
    to check 151's files; `leaders147.py` gives every season's top-rated player, the 2026 top 20 and the moves
    (`outputs/csv/leaders147.csv`, `moves147.csv`, `defense_moves147_2026.csv`); `weights147.py` the built weights,
    `--season 2015` for a season before 2018; `05_extract.py --folds wing147 --out outputs/wing_defense/stints147
    --first=2018 --last=2026` and then `lean147.py` the study's held-back leans on the new ratings; `yoy147.py` the
    year-over-year test split by the predicting season; `teamshift147.py` whole teams' moves and three made-up
    tables; `51_sheet_experiment.py` the sheet's tab "Two inputs tested".
- **Where everything is.**  Scripts `scratch/2026-12-08_wing_defense/` (git-ignored folder, committed with `git add
  -f`), outputs `outputs/wing_defense/`.  `lean.py` is the held-back read of any player trait; `23_verdicts.py`
  applies the registered rules of the first run; `36_own_target.py` refits the stopper reads on each part of the miss;
  `33_screen.py` is the direct screen with the matchup candidates.  The two reviews' probes are `review/` and
  `review2/` beside them, their logs `outputs/wing_defense/review/` and `review2/`.  The matchup files of 2018-2026
  are in `data/matchups_refetch/` (`fetch_driver.py`, `16_after_fetch.py`), copied for experiment 147 into
  `data/raw/dashboards/matchups/games/`, where the package reads them.
- **The results sheet**, "Wing defense study (Dec 8, 2026)", id `1I3YqGgW0w1WkDc91mo-TTJHoXDYwcxN5n_vHQR_mnZc`, thirteen
  tabs, the second "Full build, Dec 9" (the full build beside the published tables and
  the season so far, 252 rows, sheetId 149150: `55_sheet_full.py`, rows saved in `full_tab.json`; "Read me" gained
  row 31 on the full build and row 41 in its table of tabs), the third "Repair, Dec 9" (experiment 149's test
  build, 178 rows, sheetId 149149: `54_sheet_repaired.py`, laid
  out as the next one is; "Read me" gained row 30 on the repair and a row in its table of tabs, and "Two inputs
  tested" rows 9 and 147 now point at it), the fourth "Two inputs tested" (written again on 2026-12-08 at 10:45 PM
  with both arms side by side: `53_sheet_prior.py`,
  147 rows, laid out through `finish` of `52_sheet_rebuild.py`; with `--payload DIR` it writes what the Sheets
  connector is given, the clearing requests, the values in chunks of 50 rows and the formatting requests in chunks of
  45; a season label goes in with a leading apostrophe, or the connector reads 2000-01 as a date; the "Read me" rows
  28, 29 and 39 were rewritten by hand for both arms; `51_sheet_experiment.py` is the tab as it was before, the Box
  Adj arm alone), all written and read
  back ("Matchup results" is `46_sheet_results.py` with the names of
  `45_names_results.py`; a sentence merged across columns needs its row height set by hand, as that tab, "Read
  me", "Stoppers vs ratings", "2026 names" and "Who guards whom" have it; the other five tabs were not checked past
  their first two rows): "Read me" (`38_sheet_readme.py`), "Test cases" (`24_sheet_tables.py`), "Stoppers
  vs ratings" (`37_sheet_head.py`, `28_sheet_verdicts.py`), "2026 names" (`35_names_2026.py`), "Playoffs, 30
  seasons", "Steals and blocks", "Who rates well", "How the game changes", "Who guards whom"
  (`40_sheet_who_guards.py`, from `25_matchup_counting.py` and `39_measure_reliability.py`).  Each script writes JSON
  rows; the rows go in through the Sheets connector.
- **Leads not followed, none registered**: late in close games split by whether the defense trails (steals -0.81,
  blocks +1.28, height +1.40 when trailing; the other signs when not); `games_started_share` alone +0.18 on the
  defense target, 9 of 9; a five's defensive rebounding late and close; whether the three-point part is fewer open
  threes or the same shots missed.

## PUBLISHED 2026-12-02: Box Adj's input `missed_games_gap` early in a season (experiment 146)

- **The owner's ruling** (2026-12-01, through the question tool, on the results below): "Credit only (Recommended)".
  Switched on in commit f739b0a: `PriorSettings.early_columns = "rd143_so_far"`, `early_columns_set = "missed_games"`.
  With it on: 1,174 tests pass, 2026 comes out equal to the build before any change, and 2026-27 runs through the
  build and its standard errors' folds.
- **Published by the morning job of 2026-12-02**, site commit 3eac584 at 6:19 AM; its build says "25.2% of the season
  played, so the early columns count 0.664 of their weights: O missed_games_gap +8.114".  Against the table published
  2026-11-30: Banchero 0.06 to 1.89, Edwards 2.24 to 4.02, Haliburton 0.90 to 2.46, Wembanyama 10.20 to 10.13.
  The Changelog row, the owner's words: "Prior adjustment for players missing many games early in-season.", main
  f40bae5 the same morning, alone, after `scripts/publish_check.sh` passed on that commit.  If a morning ever fails
  because of this input, `git revert f739b0a` or the setting back to `""`, and tell the owner first.
- **Not on GitHub's main yet**: the code and notes of the branch `bugfix-pass-2026-10-22` since the last push; the site
  runs from the morning job, which builds from this working tree.  The push waits on the owner's word.
- 2026-27 with the gap on, against the morning of 12-01 on the same data: 11 players up by more than a point, all
  back from missed games (Banchero +1.87, Edwards +1.73, Haliburton +1.58), the largest fall 0.32, the top of the
  table where it was (Wembanyama 10.10).
- Not shipped, still in the package: the two-point columns (`twos_and_missed_games`, `twos`).  A faster fade for them
  is a lead for before next season.
- What follows is the build as it was handed to the owner.
- **The owner's choice** (2026-11-30, through the question tool): "Both fixes, switched off (Recommended)": add both to
  the package switched off, prove nothing changes while off, run the early-season tests through the real build with a
  noise control, dry-run the morning job, bring the 2026-27 table.  "Nothing is switched on or published without your
  word."  DECISIONS.md, "The two early-season fixes built into the package, switched off" and the three sections under
  it, holds every number.
- **What it is.**  Box Adj's line is fitted on folds that rate a season from three quarters of its games.  With
  `PriorSettings.early_columns` naming `outputs/early_columns/<TAG>/`, a season in progress short of three quarters
  is rated on its line plus early columns, an input times 1 - share / 0.75 (`src/openrapm/early_columns.py`): the
  offense's made twos and missed twos, and its missed-games gap, a player's share of his team's possessions in the
  games he has played less his share of all of them.  A finished season never reads them.  `""`, shipped, reads none.
- **Nothing changes while off**: seven tables IDENTICAL-BYTES before and after, the standard errors' folds and a
  season-so-far fold set the same file by file; 1,174 tests pass; the morning job's dry run passed with the new code
  (`PUBLISH=0`, 2026-11-30 10:45 PM).  The code has been in the main folder since 10:43 PM that night.
- **The tests through the real build** (each season of 1997-2026 rated from its season so far, scored on the rest,
  the shipped step 4): both fixes -0.45 at a tenth of a season (z -3.8) and -0.24 at a quarter (z -2.7), better in
  every era, better at every share from 0.05 to a half, and the same rating to the byte at three quarters.  That is
  about 40% of what the read from saved sums promised: step 4 takes most of the gain back.  **The missed-games gap
  alone**: -0.39 (z -4.6) and -0.28 (z -4.2), every era, and better at every share from 0.05 to a half (z -4.1 to
  -5.1).  **The two-point pair alone**: -0.12 (z -1.3) and +0.01.  Both against the gap alone: -0.17 at 0.05 (z -2.2),
  -0.06 at a tenth, +0.01 to +0.03 from 0.15 on.  This build does not support the two-point pair past the first two
  or three weeks of a season; a faster fade for it is a lead, not built.  It moves the top of
  2026-27 by more than a point (Wembanyama 10.20 to 8.91, Antetokounmpo 6.12 to 4.77) for nothing the shipped test
  can see.  The gap alone leaves the top where it is and raises players back from missed games (Banchero +1.89,
  Edwards +1.75, Haliburton +1.59), Nurkic to 4.13 on 80 possessions.
- **To switch one on** (only on the owner's word): `early_columns: str = "rd143_so_far"` and `early_columns_set` in
  `src/openrapm/settings.py`, the pinned line in `tests/test_settings.py`, PIPELINE.md's paragraph, then the morning
  job does the rest: its build, its standard errors' folds (they read the setting from the saved boosters) and the
  site.  The Detail view shows the change in the Box score column; Box Adj does not move.
- **Where the work was done**: a side checkout, `A:/code/spmm_early`, branch `early-season-weights`, no junctions,
  its commands run as `PYTHONPATH=A:/code/spmm_early/src OPENRAPM_CONFIG=A:/code/spmm/outputs/early_build/config_side.yaml`
  with the main folder's `.venv`.  Scripts: `scratch/2026-11-30_early_build/` (`night.sh` runs everything, one process
  at below-normal priority, never from 5:15 AM to 9:30 PM; `guard.sh` holds that rule).  Fold sets under
  `outputs/within/`: `early_off_cutNN`, `early_on_cutNN`, `early_pair_cutNN`, `early_gap_cutNN`, `early_noise_cutNN`;
  the 2026-27 builds `season_ratings_early_tbl_{off,on,pair,gap}.parquet`.  The side checkout and its branch can go
  once the owner has ruled; it has no junctions.
- **The owner was at the machine** on 2026-11-30 at 3:10 PM with two runs going: "pause what your'e doing, its eating
  my cpui".  By day, ask before a long run or keep it to one process at low priority; the heavy runs go overnight.

## Read 2026-11-26 to 30, nothing built: a proxy for the closest defender and his distance, then which shot stats settle faster

- **The owner's question** (2026-11-25): without tracking, who the closest defender was on each shot and how far away
  he stood, for a shot-quality model with a shooter adjustment and a defender adjustment.  DECISIONS.md holds every
  number in two entries: "A proxy for the closest defender and his distance on every shot" (six agents, the proxies
  against truth) and "The closest-defender read over two whole seasons" (the night of 2026-11-26).
- **Distance: one route works, in both eras, with no per-shot truth.**  stats.nba.com serves every shooter's attempts
  by defender-distance range (0-2, 2-4, 4-6, 6+ ft) per game date and per quarter, 2013-14 on.  Placing each quarter's
  shots so the counts come out right, starting from the shots the counts force outright, names the range on 68.3% of
  2014-15's 202,681 logged attempts (46% from the play-by-play alone) and gains a make model 0.0036 a shot, 47% of the
  true distance's gain; in 2025-26 the gain is 0.0029 (twos 0.0047 in both).  Attempts only: makes by range feed the
  result back.  Nearly all the gain is on twos, most of it at the rim.
- **Dribbles and touch time** are served the same way.  Real per-game counts add 0.0017 a shot in 2014-15 and 0.0016
  in 2025-26 on top of the ranges, all on twos, about half of it the shooter's habit; by simulation from the log,
  per-quarter counts of all three fields are worth 0.0061 against 0.0030 per game, and the real per-game counts came
  in at half to two thirds of their simulated value.
- **The defender: uncertain by every route.**  43% from heights and positions, 59% from the per-quarter
  closest-defender counts, 66 to 69% for the blocker, 76 to 79% for the fouler, 68% for the guarding defender even
  with tracking.  From the counts, a defender's make percentage allowed on twos correlates 0.73 with the truth, and
  the leading shot-blockers come out 1.8 points worse, because a block happens only on a miss.
- **The served closest-defender tables are the matchup table's charge in 2017-18 to 2023-24**: no defender-side counts
  for those seven seasons.  The shooter's ranges are served in every season; from 2024-25 about 0.65% of shots have
  none, mostly blocked shots, never an input.
- **On disk** (`data/tracking/`, none of it in git): `shotlog_openml/` and `shotlog_github_hwchase17/`,
  `shotlog_github_tdy/` (the 2013-14 and 2014-15 shot logs; the GitHub copies carry no license and stay on this
  machine), `movement_7z/` (2015-16 movement files, 3.6 GB), `pinning_counts/<season>/<date>/` (range and defender
  counts per quarter: all of 2014-15 under `2015`, all of 2025-26 under `2026`), `fields_counts/` (dribble and
  touch-time counts per game for the same two seasons).  Still gone since 2026-11-16: October's per-date dashboards,
  `data/shotframe`, `data/shotq`, the per-game matchup files of 2018 to 2026.  October's shot-quality code is at tag
  `archive/research-2026-10`, `src/eracoef/`.
- **Per-shot results** (`scratch/2026-11-25_closest_defender/`, large files not in git):
  `season/out/2015_162d_per_shot.parquet` and `2026_164d_per_shot.parquet` hold each shot's range chances and
  defender chances; `shared/shotlog_2014_full_joined.parquet` and `shotlog_2015_full_joined.parquet` the truth;
  `shared/floor_<season>_RS.parquet` the ten on the floor at every play-by-play row (`shared/floor_log.py`, 40 s).
- **Rerun, no requests**: `.venv/Scripts/python scratch/2026-11-25_closest_defender/season/season_run.py 2015` (or
  `2026`), about 10 minutes; the lead's checks, `lead_probe/season_check.py` and `season_check_2026.py`.
- **The pull of every regular season since 2013-14 is finished** (the owner, 2026-11-27, through the question tool:
  "Distance, defender, dribbles, touch (Recommended)"; it ended 2026-11-30 at 10:26 PM, `season_pull/DONE`).  On disk
  for 2013-14 to 2025-26 and for 2026-27 through 38 game dates: range counts per quarter, the defender's categories
  per quarter in 2013-14 to 2016-17 and from 2024-25, dribble and touch counts per game: 76,077 answers, none left to
  ask.  Ten requests failed in 75,511, each asked again.  Nothing of the pull is running.  A later date of 2026-27
  needs `season_pull/pull_seasons.py` run again (`plan` says what is missing); `season/check_season.py 2027
  --partial` scores the dates on disk.
- **Every scored season shows the same thing** (DECISIONS.md, "The closest-defender read over two whole seasons", the
  table of 2013-14 to 2025-26): the range chances gain a make model 0.0029 to 0.0043 a shot, the placebos read zero,
  dribbles and touch add 0.0014 to 0.0023 on top.  The league serves no tracking counts for 2024-03-09.
  `.venv/Scripts/python scratch/2026-11-25_closest_defender/season/check_season.py <season>` scores a season in 12 to
  15 minutes (never between 5:55 and 6:25 AM) and adds its row to `season/out/seasons_summary.csv`; each season's
  per-shot chances are `season/out/<season>_<dates>d_per_shot.parquet`, its dribble and touch chances
  `season/cache/<season>_<dates>d_f<dates>_dribble_Q.parquet` and `_touch_Q.parquet`.
- **Twos are not to be luck-adjusted** (DECISIONS.md, "Is a defense's two-point make-or-miss surprise luck, or the
  looks it forces?", registered before its result, 2026-11-29).  Two thirds of a team defense's half-season surprise on
  twos repeats, and the defender's distance is 16% of that, 22% at the rim.  The targets' twos stay as scored.
- **What the owner is after** (2026-11-30): "better and faster stabilization of stats. whether that be the prior or
  the target or both".  The read registered for it, "Do the looks make shot stats settle faster?": a shooter's
  two-point percentage settles in 10 games as raw makes do in 25 when it is rebuilt from where he shoots, his dribbles
  and his touch time (8 of 8 seasons; another shooter's dribbles and touch gain nothing); where he shoots plus the
  play-by-play's own shot clock does half of that for every season since 1997; the defender's distance range, the
  tracked shot clock, threes and team stats do not pass.
- **The screen of those two-point looks, done 2026-11-30: they do not pass** as inputs of Box Adj's line on the
  within-season test (DECISIONS.md, "The two-point looks on the within-season test: they do not pass";
  `scratch/2026-11-25_closest_defender/screen/`).  What the screen did find, that early in a season the line trusts a
  hot start on twos and a share of possessions made small by missed games, became the build in the section above.
- **Not pulled, the owner's call later**: the playoffs (581 dates); dribbles and touch per quarter (32 requests a date
  in place of 8); the shot-clock counts (the tracked shot clock added nothing at its best); a daily pull of the season
  in progress, which any input adopted from these counts would need in the morning job.
- **Waits on the owner**: which player a blocked shot's defender is, the closest at the release or the blocker; the
  shot-quality model itself.

## PUBLISHED 2026-11-26, main 473c6b0: the ratings' standard errors (the owner: "publish")

- The Ratings page has a column headed SE beside Total, and beside OpenRAPM in Detail; the hover line, the owner's
  approved wording: "Standard error: sampling noise from this season's games. Does not cover model bias."  The owner
  threw out the header ± as confusing.  DECISIONS.md, "The standard errors built"; PIPELINE.md, "The ratings' standard
  errors".
- `outputs/rating_errors_product.parquet` is in place, so from 2026-11-27 the 6 AM job keeps its boosters, rates 2027
  thirty more times, about 2 minutes, and writes 2027's rows; neither call is a step.  Read the first morning's log.
- How to say what it is, after the owner's correction: an ordinary standard error, sampling noise.  It includes the
  noise in a player's box score stats, the larger half; it leaves out the model being wrong the same way every time
  about a kind of player, and the pull toward the box-score prior.  Never "if the games had come out differently".
- 2027's ratings moved by 0.06 at most with the push: the evening rebuild read the league's hustle dashboards as they
  stood at 5:30 PM.  The Similarity and Power files were rewritten on them.
- Waits on the owner: a Changelog row and an About line, their wording.
- Side files safe to delete: `outputs/season_ratings_se2027*`, `outputs/prior_models_se2027.pkl`,
  `outputs/within/se2027_k10`, `outputs/season_ratings_sepreview*`, `outputs/rating_errors_se_try.parquet`,
  `outputs/rating_errors_sepreview.parquet`, `outputs/csv/season_ratings_se_try_step4_multipliers.csv`.

## Start here (updated 2026-11-24, afternoon): the bias question answered and the page published

- **The answer to the owner's bias question** (DECISIONS.md, "The Bias page's leans on held-back games" and the two
  entries after it): on games the ratings never saw, no box stat on the page leans the same way in all three eras;
  made free throws +0.006 against the in-sample +0.69.  The page's in-sample columns described how a season's ratings
  sit on their own games; they found no credit error, toward players or teams.  Off-court plus-minus does lean,
  -0.34 per standard deviation, every era, both widths: OpenRAPM marks down players whose team did well with them on
  the bench more than new games bear out.  A lead, kin to check 145; not yet raised as work.
- **PUBLISHED 2026-11-24, main 919b06d** (the owner: "Held-back, drop ’27", then "Publish as is"): the Bias page's
  "vs game results ’27" column is off; "vs game results, last 10 seasons" reads `params/bias_held_back.json`, the
  held-back read's 2017-2026, fixed until a new build is adopted (PIPELINE.md, the Bias section, says how to refresh
  it).  `game_results.py` and its test were removed, nothing running them.  The morning job's bias step now reads no
  designs.  GitHub's tests and the Pages build passed; the live file checked.
- **Transition attempts on defense**: the Box Adj read the owner okayed was already run, experiment 143's read 1:
  -0.047, z -2.36, worse in 2017-2026 (+0.020), failed.  DECISIONS.md, "Where a new input goes".
- **The owner, 2026-11-24, offered the off-court lead, a box-score prior screen for transition attempts, or stopping:
  "Stop here".**  Both leads stay in the record; neither is open work.
- Scripts: `scratch/2026-11-24_bias_heldback/` (`heldback_lean.py` the read, `show.py` the tables,
  `write_params.py` the page's file).  The owner's full table: the Google Sheet "Bias page leans on held-back games
  (Nov 24, 2026)", https://docs.google.com/spreadsheets/d/1NJnxw5em78PolGnXu7FSRXqF564OBtwMcb4mRVrGcfU

## The session before: the bias question as handed over (written 2026-11-24 morning)

**The question.**  The owner, 2026-11-24, on the Bias page: "What lessons can we take from the biases we see?  Credit
error to players?  Or is this team/coach level credit we can't confidently give (or can't confidently deduct)".  Today's
in-sample reads could not answer it; the held-back games can.  The session has two parts: one decision for the owner,
then one read, no rating built.

### Where it stands

- **Live since 2026-11-24, main 5fed7e0**: the Bias page's three columns, "vs consensus ’27" (OpenRAPM minus a consensus
  of xRAPM 50%, xrapm.com's 3-year RAPM 30%, DARKO 20%, the owner's; LOKI and Pulse dropped, no 2026-27 LEBRON exists),
  "vs game results ’27" and "vs game results, last 10 seasons".  The morning job refreshes all three; its bias step
  takes about 14 seconds.  Code: `src/openrapm/bias.py`, `game_results.py`, `commands/site.py` (`write_bias`),
  `docs/bias.html`.  Unpushed on this branch since: notes and two scratch scripts only.
- **The game-results columns are in-sample.**  Each season's team-games against that season's own published ratings,
  which were fitted on those games: least squares of each team-game's miss on the share-weighted stat of the ten on
  the court, each season's width free, no ridge; OpenRAPM minus the games, per player per standard deviation.
- **Today's in-sample reads, all withdrawn as evidence of a credit error** (`DECISIONS.md`, "The Bias page's ten-season
  lean: player credit or team credit?" and the adversarial checks after it; scripts in `scratch/2026-11-24_bias_split/`):
  the ten-season column reads box-score volume over-credited, made free throws +0.69 at 5.3 errors.  A free level per
  team-season doubled it, +1.11, which first read as player credit.  Then the checks: keeping only stints that start
  with the score within 5 cuts the leans by a third to two thirds; a level per eighth of each team's season takes the
  rebound and block leans away; and at OpenRAPM's own width on close-score stints every volume lean turns negative,
  made free throws -0.40, error 0.25.  Rest, the season's end and the shrink change little.
- **The held-back games already disagree with the in-sample reads.**  The synergy scan of 2026-11-23
  (`outputs/synergy/rd143/scan_summary.csv`, analysis "single", term "lean per player"; its sign is positive when the
  games rate the players higher, the opposite of the page's) reads nothing on offense: free-throw attempts -0.019,
  z -0.4; used possessions +0.023, z 0.4; turnovers -0.019, z -0.5.  On defense: transition attempts -0.289, z -6.0;
  weight +0.128, z +4.0; used possessions -0.075, z -2.0.  It did not read the page's own 13 stats.

### Part 1: one decision for the owner, first, through the question tool

What the page's game-results columns should measure, now that the in-sample version is known to mix width, score
state and credit.  The options, each with today's numbers in the question:
1. Keep them as they are: a description of where OpenRAPM stands from a season's own games.
2. Replace "last 10 seasons" with the held-back version Part 2 builds: the within-season test's own games, out of
   sample, the margin and garbage time free.  It can cover finished seasons only, 2017 to 2026, until 2027 has
   within-season folds after its Finals; "vs game results ’27" stays in-sample or goes.
3. Take both game-results columns off and keep "vs consensus ’27" alone.
The page change is the owner's to word and to publish; a column change goes through a side checkout, as all three of
today's did (the morning job runs this working tree).

### Part 2: the read, held back, no build (about 2 hours)

**Register in DECISIONS.md before any result.**  The rule proposed here: a lean of one of the page's 13 box stats
counts as a credit error when, on held-back games, it has the same sign in all three eras, 1997-2006, 2007-2016 and
2017-2026, is beyond 2 errors over the 30 seasons, holds both with each fold's width free and at OpenRAPM's own width,
and its shuffled copy reads nothing.  Report the whole table, every stat, each era, never a prose list.

**What to build.**  The page's lean, read on the held-back stints of the incumbent's within-season test:
- The stints: `outputs/synergy/rd143/stints_<season>.parquet`, every held-back stint of `rd143`, 30 seasons, both
  fives (`o1..o5`, `d1..d5`), `y`, `w`, `rating_sum_off`, `rating_sum_def`, the miss's free terms (`is_gt`, `margin`,
  `margin_frem`, playing time, stand-ins), `repeat`, `fold`, `team_off`, `team_def`.  The miss is points per 100
  minus the ten players' ratings after the shipped shrink (`scratch/2026-11-23_synergy/extract.py` says how).
- The stats, from each fold's own fit games only: `outputs/within/rd143_early/` (1997-2016) and `rd143_within/`
  (2017-2026), `players_<season>_r<repeat>_f<fold>.parquet`, 241 columns, among them the page's 13 rates
  (`free_throws_made_per100`, `twos_made_per100`, ...), one row per player and side (`side`, `possessions`), a
  player's rate the mean of his two rows as `bias.player_stats` takes it.  Standardize each within its fold on
  players with 60 or more offensive possessions, weighted by them, as `commands/site.shown_z` does for the page.  Never a season-total column:
  those leak the held-back games (DECISIONS.md, measurement traps).
- The fit: `scratch/2026-11-23_synergy/scan.py`'s "lean" term, the sum of the five's values, read per season with its
  free terms (team levels per fold, home, playoffs, garbage time, margin, margin times time left, the five's playing
  time), then across seasons as check 154 reads it.  Two runs: as scan.py has it, with the rating sums, their squares
  and product free (width free), and with them out (own width).  Turn the sign to the page's: OpenRAPM minus the games.
  Simplest route: give `extract.py`'s `TRAITS` the 13 rates and write a new folder, or a short script that joins the
  saved stints to the fold players' files directly.
- Beside it, each stat's shuffled copy, shuffled among the fold's players, as scan.py's null does.

**If a lean passes**, it is a candidate, not a change: a Box Adj read through the saved sums or the direct screen
(`scratch/2026-11-03_direct/direct_screen.py`; "The next research path" below has how to point each tool at today's
files).  Box Adj already holds the 13 rates as inputs, so a straight-line usage lean would already be in its weights;
a candidate has to be something the line cannot draw, such as the box-score prior times his share of team possessions,
read 3 of 2026-11-18.  Report and stop: a full build needs the owner's word.  **If nothing passes**, the answer to the
owner is "no credit error the held-back games can see on offense"; the defense leads the scan already has, transition
attempts and weight, are the next candidates, and whether they are already among Box Adj's inputs is the first thing
to check (`second_prior.INPUT_SETS`).

### Traps learned 2026-11-24

- **An in-sample lean is not an error.**  The ratings were fitted on the same games.  Read leans on held-back games.
- **Minutes follow the score.**  A star's share of a game is lower in comfortable wins and higher when chasing, so a
  share-weighted stat is partly an outcome.  Team-games pool that away; hold the margin, or keep close-score stints.
- **A team-season level is a constant.**  It takes away nothing that changes inside a season: coaching changes,
  trades, other players' injuries, form.
- **Width and usage are tangled.**  Good players have more of every volume stat, so a free width and a stat lean
  trade off; read both with the width free and at OpenRAPM's own width, and believe only what both say.
- **Signs.**  The page reads OpenRAPM minus the other source, positive when OpenRAPM rates those players higher; the
  scan reads the games' lean, positive when the games rate them higher.
- **The Bias page's errors leave one team out.**  By game alone was too small: the true ratings of a simulated season
  read +0.20 against 0.05.  Shuffling the stat among players was too small on 2027 (0.21 to 0.26 against 0.16 to 0.92):
  a shuffled stat loses its overlap with the ratings.
- **A side checkout has no data.**  Run its code with `PYTHONPATH=<checkout>/src` and `OPENRAPM_CONFIG` at a copy of
  `config.yaml` whose `paths` are absolute into `A:/code/spmm` (trap 6 below); it needs no junction.  Check it for
  reparse points before `git worktree remove`, which needs no `--force`.

## Done 2026-11-23: lineup synergies, read-only

DECISIONS.md, "Lineup synergies, 23 statistics on both ends".  Every held-back stint of `rd143` saved with both fives in
`outputs/synergy/rd143/`; `scratch/2026-11-23_synergy/scan.py` scores any lineup statistic in 2 minutes, `null.py`
gives check 154's career null.  Every synergy found is an overlap: on offense the ball, one creator best; on defense
size, two players 6'9" and up best.  No complement past z 2.  Reported to the owner; nothing proposed yet.

## Done 2026-11-20: experiment 145, the ridge penalty on the within-season test: 13,037 stays

DECISIONS.md, "Experiment 145".  Four full builds at step-3 penalties 6,500, 4,400, 9,000 and 18,000, Box Adj's line
held: `scratch/2026-11-20_ridge/build145.sh`, started 12:16 PM, log `outputs/ridge145/driver.log`, markers in
`outputs/ridge145/done/`, chains `ridge<penalty>`.  About 75 minutes each.  Also on 2026-11-20: the hustle padding
read passed on four of six defense inputs, and the owner stopped it before a build ("Stop here").

## Done 2026-11-20: experiment 144, three-point luck out of the offense's target

DECISIONS.md, "Experiment 144" (registered before any result).  The offense fitted on the defense's own target,
`--offensive-target points_with_expected_opponent_threes_late_as_scored`, by README.md's passes with Box Adj's line
refitted: `scratch/2026-11-20_offense_threes/build144.sh`, started 9:40 AM, log `outputs/off3_144/driver.log`, markers
in `outputs/off3_144/done/` (a rerun skips finished steps).  Names: `off3_144_base`, `off3_144_line`, `off3_144`,
`matched144`.  **Result: fails the rule**, within-season -0.022, z -0.70, eras +0.003, -0.091, +0.021; before the shrink -0.083, z -2.85; year over year a tie.  **Left off by the owner 2026-11-20** ("Leave it off"); next, early-season defense.

## Done 2026-11-19: experiment 143, two defense inputs in Box Adj, ADOPTED and PUBLISHED (71436f5)

DECISIONS.md, "Experiment 143" (registration, the four reads, the full build, the product build, adoption, publish).

- **Shipped now:** Box Adj's line `rd143_line` on `context_types_no_age_team_zones_defence_only_centred`: today's 56
  inputs an end plus, on the defense end alone, his offensive rebound share and his close-game share (his share of his
  team's possessions in the last five minutes of the fourth quarter or overtime within 5, minus his share of all of
  them, padded by 50; `second_prior.DEFENCE_ONLY`).  The shrink reads `rd143_early,rd143_within` and `rd143_k10`.  The
  published tables are `product143`'s; the ones before are `*_before_rd143*`.
- **What it did:** within-season -0.099, z -3.62, every era better (1997-2006 at noise-control size); year over year a
  tie as built.  The line now weighs defensive rebounds about four times as heavily on defense and offensive rebounds
  against it; mostly-offensive-rebounding centers fall (Robinson 2.40 to 1.42).  WOSA's 2025 and 2026 leader became
  Jokić over Gilgeous-Alexander; WOSA leaders also changed in 1999, 2006 and 2017.  The owner saw all of it and chose
  "Adopt and publish".
- **Done:** the noise control `noise_rd143`, -0.012, z -1.37, by era -0.031, -0.010, +0.004; the chain names
  `rd143` and it (`scratch/2026-11-19_box_adj_reads/incumbent143.py`).  The Changelog row is live ("Box-adj now reads two more defensive inputs.", 9e43827).  **Left to do:** the Power table's weights, not refitted (check 166 cannot run on today's build).
- **Read 4's candidate, not built:** one ChimeraBoost step on what the line leaves read -0.085 and -0.054 on two draws;
  a build would average several draws.  The owner chose the two inputs first.
- **Leak caught:** 13 tracking columns are season totals a fold only rescales; they leak and were left out of the
  screen (DECISIONS.md, measurement traps).

## The next research path, the reads on Box Adj (done 2026-11-19, above)

**Approved by the owner on 2026-11-18** ("box adj is good ... the rest is fine"), not started.  The plan with the
whole ranked list: `C:\Users\Nathan\.claude\plans\what-are-some-possible-zippy-quill.md`; the record:
DECISIONS.md, "The research paths of 2026-11-18".  Four reads, all from saved held-back games, no rating built, 3 to 4
hours.  **Report and stop**: a read that passes goes to the owner as a candidate for a full build, through the
question tool; nothing is built on a read alone.

**Why Box Adj.**  It is the only part of a rating fitted on the within-season test, about 45% of a regular's rating,
and the last three gains came from it: its weights fitted on that test, 0.488; the team's shots by five zones, 0.183;
its training seasons faded by distance, 0.133.  The season's games take back 57% to 60% of a prior change that moves a
team's total and 12% to 14% of one that moves credit between teammates, so only the second kind is worth trying, and
Box Adj holds team totals by construction.

**The rule, registered before any read** (experiment 140's, used for the zones and the fade): a read goes forward when
it is better than today's line in every era, 1997-2006, 2007-2016 and 2017-2026, and by more than 0.042 over the 30
seasons, with its shuffled control at nothing.  Between two that tie, the simpler one.  A read from saved sums gives the
sign in each era and overstates the size: the fade read 0.207 and built 0.133; age out read 0.031 and built 0.027.
Register each read in DECISIONS.md before its result, as "Experiment 142, read 1" was.

**What is on disk for it.**

| what | where |
|---|---|
| the held-back games the line is fitted on, rated without Box Adj | `outputs/within/rebuilt_base_early`, `rebuilt_base_within`; saved models `outputs/prior_models_rebuilt_base.pkl` |
| each of those sets' players, 239 columns rebuilt from its own games | `players_<season>_r<repeat>_f<fold>.parquet` inside those folders |
| today's line: its sums and each set's inputs | `outputs/second_prior/noage142_line/sums_<season>.npz`, `inputs_<season>.parquet`, `run.json` |
| the same with age, the line before it | `outputs/second_prior/rebuilt_line` |
| the incumbent's test tables, held-back games and noise control | `noage142`, `noage142_early`, `noage142_within`; `noise_noage142` |

A season's sums hold 114 columns: each end's fitted part, then 56 inputs for offense and 56 for defense, in the order
of `second_prior.INPUT_SETS["context_types_no_age_team_zones_centred"]`.  `rating_line._solve(total, columns, 1e-4)`
gives the weights on any subset of columns and `RatingSums.error(weights)` the within-season test's error at them.
Today's line for a rated season is solved on the seasons more than one from it, each counted
`second_prior.season_weight(other, rated, 8)`.  `scratch/2026-11-18_age_out/age_out_read.py` is the shortest working
example of such a read: 30 seasons, paired by season, by era, in seconds.

**The four reads.**

1. **More inputs** (`scratch/2026-11-03_direct/direct_screen.py`, `build` then `read`, about 8 minutes a pass).  On
   2026-11-03 every candidate added to the line at once read 0.830 better, 28 of 30 seasons, eras z -7.24, -4.73,
   -1.25; the team rates that were adopted were 0.218 of it; 172 shuffled candidates cost 0.244.  The add-one and
   drop-one tables were lost with the data.  To run it today:
   - `FOLDS_TAG` to `rebuilt_base_early,rebuilt_base_within`; `inputs_dir` to `outputs/second_prior/noage142_line`.
   - Its within-layer multipliers come from a csv of a full build, `season_ratings_ctx110_step4_multipliers.csv`,
     gone.  The line's own fit computes them from the same held-back games with
     `commands.build.within_layer_multipliers`, as `commands/second_prior.run_second_prior` does; use that.
   - It solves on every training season alike.  Add the fade: each training season's sums `.scaled(season_weight(...))`.
   - Take `age`, `age_at_first_season`, `age_at_debut` and every career column out of the candidates; `NOT_INPUTS`
     already holds the career ones.  `playoff_share` stays out: a coach's choice made after the held-back games.
   - The tracking columns are season totals and leak the held-back games; the screen drops any column equal across two
     sets of one season (`panel_candidates`).  Keep that check.
   - Two candidates to build, from each set's own games only: his share of his team's possessions in the fourth
     quarter and overtime with the margin within 5, set beside his share of all of them; and minutes per game.  The
     stint rows carry `period`, `margin_h` and `frac_rem`; `garbage_time_share` in `data/panel.py` is the pattern.
   - Then forward steps: the best candidate by the rule, added, and again, each beside its shuffled copy, until none
     passes.  Report the whole table, every candidate's verdict, never a prose list.
2. **What the LightGBM is worth beside the line.**  On 2026-11-03 dropping the box-score prior from one end of the
   line cost 0.060 on offense and 0.082 on defense; it is 92% to 94% a straight line on its own inputs.  Not read
   since the zones, the fade or age out, and never year over year.  The read: today's line without its `box_prior`
   and `box_prior_other_end` columns, with the LightGBM's own inputs offered to the line directly,
   `features.FEATURE_SETS["hustle_no_three_pct_self_creation"]`, 18 a side; those not already among the line's inputs
   are candidates of read 1's screen, so this is two more rows of the same pass.  The hustle inputs exist from 2017
   only: read 2017-2026 with them and every era without.  **A small cost is not a reason to drop the LightGBM by
   itself**: it alone sets each team's total in the prior, which the within-season test cannot see and the
   year-over-year test can.  A result here goes to the owner as a question, with what a build without it would have
   to show year over year.
3. **The box-score prior's weight by playing time.**  The line gives the box-score prior one weight for a starter and
   a tenth man alike.  The read: one more column an end, the box-score prior times his centered share of team
   possessions, scored like any candidate.  It is the backup-bigs question the tests keep visible,
   `tests/test_vs_consensus.py::test_backup_bigs_are_not_in_the_top_twenty`.  A product of two inputs is not in the
   saved sums: it needs the per-player sums of read 4, or a column in read 1's screen.
4. **Trees on what the line leaves** (`scratch/2026-11-10_boost_vs_line/player_sums.py`, 22 minutes, then
   `boost_vs_line.py`).  One step at ChimeraBoost's defaults read 0.100 better, 21 of 30, eras -0.111, -0.066, -0.124;
   a second random draw 0.115; shuffled targets +0.004.  DECISIONS.md, check 167: "A fit that repeats the step, or
   weighs teammates, could find more or the same; none of that was tried."  To run it today:
   - `player_sums.py`: `FOLDS` to `rebuilt_base_early,rebuilt_base_within`; `SCREEN` and `LINE` to `noage142_line`,
     whose folder holds both the inputs and the sums; `OUT` to `noage142_players`.  Its built-in check must pass: each
     season's per-player sums, projected on the line's columns, give back the line's own sums.
   - `boost_vs_line.py`: `NAMES` to the list without age, the folder to `noage142_players`, and the fade in `scores`
     and `block_columns`, where every training season counts alike today.
   - Then repeat the step: targets at the line plus the trees so far, a new column, weights solved again, up to five
     steps, with `BOOST_SHUFFLE=1` and a second `BOOST_SEED` at each.  The per-player sums hold the whole quadratic,
     so no ridge is solved again.  chimeraboost is installed in the environment and is not a dependency of the package.
   - Three seasons to a block, a block's models fitted on the seasons two or more away: keep it, and write down that
     a later step's targets come from columns whose models saw other blocks.  The shuffled control is what says
     whether that matters.

**Traps for these reads.**

- A candidate built from lineup results restates what the ridge already reads from the same games.  Fitted through
  the ridge it loses its weight by itself, which is why the direct screen exists; a candidate scored any other way
  must first pass `scratch/2026-11-03_team_rates/why_it_lost.py`'s check.
- 2017-2026 is the weak era for added inputs: more columns, more noise, and before the fade it wanted a stronger
  penalty on the line.  Read the line's penalty, 0.0001, again at 0.001 to 0.1 once inputs are added.
- In 1997-2006 the noise control alone reads 0.031 better, z -3.2.  A gain there of that size is not a gain.
- 2007-2016 is the era that fails most often.  Say which era failed and by how much; a tie is not noise.
- Every one of these is a read.  A full build is `bash scripts/experiment_chain.sh NAME
  points_with_expected_opponent_threes_late_as_scored "EXTRA RATE FLAGS"`, 70 to 120 minutes on this machine, and
  needs the owner's word.

**After these reads, the ranked paths none has started** (the plan has what the record says of each): three-point
luck out of the offense's target, as the defense's target has it; early-season defense, the hustle rates' padding
first; the ridge penalty, 13,037, never read on the within-season test, and the owner's EM idea; lineup terms from the
self-creation check; lineups against the league's official minutes.

## Where it stands, 2026-11-19

DECISIONS.md holds every number, from "The data deleted and rebuilt" to "The morning of 2026-11-19".

- **The data was deleted on 2026-11-16 and rebuilt on 2026-11-17.**  `git worktree remove --force` on old side
  checkouts followed their junctions into `data` and `outputs`.  **Never remove a side checkout before unlinking its
  junctions.**  Every earlier experiment's saved files are gone; what is on disk is the rebuild's and this week's.
  Backup of the rebuild: `D:\openrapm_backup\2026-11-17`.
- **Age is out of Box Adj: adopted and published 2026-11-19** (experiment 142; site 102e307).  The shipped line is
  `noage142_line`, 56 inputs an end; the shrink reads `noage142_early,noage142_within` and `noage142_k10`; the
  published tables are the full build `product142`'s, the ones before kept as `*_before_noage142*`.  It cost 0.027 on
  the within-season test, none of it since 2017, and its year-over-year cost is all a season's ratings asked about the
  season after it.  No 2026 total moved 0.1; two WOSA leaders changed by a hair, 1999 and 2003.
- **The incumbent is `poly152`, its noise control `noise_poly152`**, -0.005 on the within-season test; the chain
  names both since 2026-12-25.  Before it `est151a` and `noise_est151a`, -0.006; before that `wing149` and
  `noise_wing149`, -0.012.  Check 151's errors on the incumbent before it, `rebuilt`: 3,455.273, 3,595.240 and 3,932.011 by era.
- **The morning job waits for one game.**  0022600265, Hawks at Thunder of 2026-11-18, came from the league with every
  play-by-play description blank, so it builds no stints.  `config.yaml`'s `no_stints_accepted` names it (the owner:
  "skip the game for now but we should keep checking for it"): the season is rated without it, every morning asks the
  league again, and the day a morning's log says it has stints, take it off the list.  Basketball Reference's page for
  the game was not used: Sports Reference's terms bar feeding its pages to a model.
- **Main holds everything but notes**, 5fed7e0 since 2026-11-24, GitHub's tests green.

## Waiting on the owner

1. **Your word on any read of the next research path that passes its rule**, before a full build.
2. **Google's AI answers.**  The robots file cannot keep the site out of the AI answers inside Google search; that is
   the Search Console setting under Settings, "Search generative AI", in the owner's account, if it is live there.
3. **The side checkout `A:/code/spmm_cleanup`** and its branch `cleanup-2026-11-16`, merged: remove them or keep them.
   Unlink its junctions first.
4. **The phone notice.**  Install the ntfy app and subscribe to the topic in `outputs/daily/notify.conf`, given to the
   owner in chat on 2026-11-09.  A test line: `bash scripts/daily_notify.sh "test"`.
5. **The link preview's one sentence**, for the six pages' `description` and `og:description`.
6. **No Changelog row for age out of Box Adj for now** (the owner, 2026-11-19: "since we haven't explained box adj
   just leave it for now").
7. **Changelog rows**, in the owner's words: the robots file and the credit line; the rookies button, WOSA, the page
   opening on the season in progress, the Detail view, Detail's Leverage and WOSA columns, Similarity's search box, the
   Power page's one rating, the Similarity and WOSA corrections and the Power table's new weights.
8. **Page text that no longer matches the code.**  About: "Share of league games played", held at a quarter while a
   season is in progress; "vs league average" on the hustle rows only, though the box inputs are centered too; "All
   stats use padding method" beside ten "Not padded" rows.  Power: the column tips leave out the Last 10 row, the
   multipliers and blowout possessions counting half.  Ratings: the Leverage tip says close games where the code
   compares moments inside each game.
9. **Verdicts still open in the experiments table**: defense's boosters at 330 trees, a tie, recommended off;
   self-creation with estimated passes; the play-by-play and matchup input screens; the team rates without the direct
   plus-minus.  The three removed priors' rows read not adopted.
10. **Sheet "OpenRAPM experiments", row 66**: a stray copy of the early-season padding row; one click.
11. **The Bias page, 2026-11-24**: what its game-results columns should measure (Part 1 above); a Changelog row for
    the three-system consensus and the new columns; the hover lines of the two game-results headers, which are mine.
12. **The closest-defender read, 2026-11-26 and 27** (the section near the top): which counts to pull for the other 12
    seasons, the playoffs, and the defender on a blocked shot.
13. **Box Adj early in a season**: ruled 2026-12-01, the input `missed_games_gap` alone, on; published 2026-12-02
    (3eac584) with its Changelog row in his words (f40bae5).  Still his: the push of the code and the notes to
    GitHub's main; whether to refit the Power page's weights on ratings with the input (check 166); the side checkout
    `A:/code/spmm_early` and its branch `early-season-weights`, merged and without junctions, to remove or keep.
    `scripts/publish_check.sh` in a fresh checkout needs the main folder's Python: its `PY` line points at the
    checkout's own `.venv`, which a checkout does not have (2026-12-02, run with that line changed in an untracked
    copy).  He reads the input by its name in the code: on 2026-12-01 "missed-games
    credit", a label of mine, cost three messages before he could word the row.
14. **Shell scripts' line endings.**  The repository sets no rule and git here converts on checkout, so a fresh
    checkout holds `scripts/daily_update.sh` with Windows line endings, which bash will not run; the main folder's
    copy is sound only because git has not rewritten it.  One line in a `.gitattributes`, `*.sh text eol=lf`, closes
    it.
15. **The wing defense study's two inputs** (the section at the top): adopted by him and published on 2026-12-09
    (site 40a2e2f), its Changelog row in his words live (6e72670), the push of the code to GitHub's main approved
    the same day.  Still his, offered 2026-12-09 and not picked: whether to refit the Power page's weights on the
    new ratings, which first needs seven season-so-far fold sets built for them; whether to refresh the Bias page's
    game-results column, which still describes the ratings before the change.  Open: how opponents' threes are
    priced on defense; the big men's under-rating, about 0.5 on held-back games, which this change does not address.

## What ships

| part | plain name | module | as shipped |
|---|---|---|---|
| step 1 | the label | `rapm.py` | one RAPM per player over every finished season but the rated one; penalties 40,000 / 40,000 / 0; the defensive label un-shrunk |
| step 2 | box-score prior | `box_prior.py` | LightGBM `lgb1_tune2`, linear leaves; inputs `hustle_no_three_pct_self_creation_no_body`, 17 on offense and 16 on defense; five player folds; 10 bags; part-season rows at a quarter, a half and three quarters |
| between 2 and 3 | Box Adj | `second_prior.py`, `rating_line.py`, `early_columns.py` | line `est151a_line` on `context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred`, 60 inputs an end and 58 in a season before 2018, which has no matchup box scores and is solved without the two matchup inputs on defense, harder cover and turnovers forced, each padded for a player of few matchup possessions (`config.yaml`, `matchup_defence_few_possessions: padded`); none of them his age, weights fitted on the within-season test through the ridge, team totals held, penalty 0.0001, each training season counted half for every 8 seasons from the rated one; the Detail view's Box score column learned first (`box_first`); since 2026-12-01 a season in progress short of three quarters also reads the offense's missed-games gap, fading to nothing at three quarters (`early_columns` `wing149_so_far`, set `missed_games`) |
| step 3 | the rating | `prior_rapm.py` | RAPM pulled toward the prior, penalty 13,037; the season in progress holds its prior scales at the 8 nearest finished seasons' mean through a quarter of its season, then a straight line to its own at three quarters |
| step 4 | the shrink | `prior_shrink.py` | both parts multiplied, 8 nearest fold seasons, folds `est151a_early,est151a_within`, read to a full season with `est151a_k10`; two layers, the within layer times 0.7663 on offense and 0.9968 on defense; defense factor 0.8682 before 2017, 0.8704 from 2017 |
| step 5 | swap adjustment | `swap_adjust.py` | off: applied share 0 |
| | WOSA | `wins.py` | wins over the 150 most-started players' average, from the regular-season rating alone, 30 rating points a win |
| | Power | `power_forecast.py`, `data/power_files.py` | Power at its multipliers plus the last-10 stats; a smooth curve per side and stats weights in `params/power_forecast.json`, refitted 2026-11-09 by check 166 |

`settings.py` is the source for every number above and names the experiment that set each.

**The published rows of the seasons through 2016-17 are the build of 2026-11-19's, not today's settings'.**  The
owner adopted experiment 149 on the word that seasons before 2017-18 keep their numbers, so on 2026-12-09 the
published tables took the full build's rows of 2017-18 on and kept the rest (`scratch/2026-12-08_wing_defense/
copy149.py`).  A build of 1997 to 2013 on today's settings gives the published rows to 1e-12.  A build of 2014 to
2017 does not: the shrink's multipliers of those seasons read 2018's held-back games, which changed, so its rows
differ from the published ones by up to 0.013 at the shrink and 0.018 in a column of the final table.  A full
build that writes `product` moves those four seasons by that much unless their rows are held again; say so to the
owner before one is published.

## The morning job

`scripts/daily_update.sh`, Task Scheduler "OpenRAPM daily update", 6:00 AM, from the working tree's code; about 13
minutes.  PIPELINE.md, "The morning job", lists its commands and what protects it.

- **It runs the working tree.**  No edit under `src/` or `scripts/` of `A:/code/spmm` between 5:50 and 7:30 AM.  Work
  that touches code goes in a second checkout, as the cleanup did, and reaches `A:/code/spmm` by one fast-forward once
  proven.  After any change to the job, the stints, the build or the site step: `PUBLISH=0 bash
  scripts/daily_update.sh`, 12 minutes, which writes the site's files to `outputs/daily/site_dry` and says how it
  ended in `outputs/daily/last_dry.txt`.
- **`outputs/daily/last.txt`** says how the last real morning ended; `outputs/daily/<date>.log` is its log.
- **When it fails** the phone gets one line, and yesterday's ratings stay up.  A game that failed the games check has
  had its cached files removed and is fetched again by the next run.  A game whose points differ from its box score
  for good goes in `config.yaml`, `points_mismatch_accepted`.  A game the league posted without usable play-by-play
  goes in `no_stints_accepted`: the season is rated without it, every morning asks for it again, and the check says
  when it can come off.  Since 2026-11-19 it holds 0022600265, Hawks at Thunder of 2026-11-18, every description
  blank (the owner: "skip the game for now but we should keep checking for it").
- **A second task, "OpenRAPM morning check", 8:00 AM**, sends the notice when `last.txt` lacks the day's date.
- **A command that writes the name `product`** is refused here unless `OPENRAPM_WRITE_PUBLISHED=1` is typed before it.
  A long one takes the lock first:
  `( . scripts/daily_lock.sh; take_lock "what it is" || exit 1; trap release_lock EXIT; COMMAND )`.
- **June 2027.**  The morning after the Finals the job stops after its ingest, `last.txt` reads "stopped", one notice.
  That day: `openrapm data hustle-games 2027 2027 --force`, `openrapm data matchup-games 2027 2027 --force`,
  `openrapm data panel --force`, `openrapm data panel --so-far 0.25,0.5,0.75 --force`, then a full build of every
  season, the site's files, a refit of `params/power_forecast.json`, and the publish on the owner's word.  In October
  2027 raise `last_season` in `config.yaml` and `SEASON` in the job.
- **The first playoff morning of 2027** is the WOSA lock's first live use: 2027's WOSA should stop moving.

## Publishing

The site is `docs/`, served from `main`.  Nothing is pushed without the owner's word, but for the morning job's data.

    git fetch origin main && git merge --no-ff origin/main      # the job's data commits; the merge has been clean
    bash scripts/publish_check.sh                               # the lint check, every test, the tutorial, on a clone
    git push origin HEAD:main && git fetch origin main && git branch -f main origin/main
    gh run watch --repo bbstats/openrapm                        # GitHub's tests, then the Pages build

- A page that reads a new data file goes to main in the same push as the first copy of that file, and the code that
  writes it: the morning job writes from the working tree into a checkout of main.
- A new build of the ratings: `openrapm site --openrapm-decomposition --similarity --power --power-forecast`, then
  refit `params/power_forecast.json` (`scripts/checks/172_power_smooth_weights.py --write`, after its season-so-far
  ratings are rebuilt on the new build).
- A page is checked in a browser before it goes: `playwright-core` with the installed Chrome, at 1,280 and at 390
  pixels, and its tables against the live site's, row for row.
- **The live site bars AI fetchers.**  A tool that fetches pages for an AI, the WebFetch tool among them, is refused by
  openrapm.com's robots file; read the live site with `curl` or a browser.  To refresh the crawler list:
  `scratch/2026-11-16_cleanup/make_robots.py <commit of ai.robots.txt>`, read the diff, run `tests/test_site_pages.py`.

## How an experiment is judged

| reading | script | rule |
|---|---|---|
| within-season WOWY test | `scripts/checks/151_wowy.py` | better in every era against the incumbent, the noise control beside it |
| year-over-year test | `scripts/checks/63_yoy.py` | not worse at a paired z of +2, read at each side's width matched to the incumbent's |
| the eye check | `scripts/checks/66_compare.py` | the 2026 top 20 |

- The incumbent is `poly152`: tables `outputs/season_ratings_poly152*`, folds `poly152_early`, `poly152_within`,
  year-over-year score 8.6918.  Its noise control is `noise_poly152`: -0.005 on the within-season test, paired z
  -0.71, 18 of 30, and -0.018, z -2.69 in 1997-2006 alone, so that era is read beside it.  The
  tables at the width settings before 2026-12-25 are `season_ratings_poly152_oldwidth*`.  The
  incumbent before it, `est151a`, and `noise_est151a` are still on disk.  Both are the defaults at the top of `scripts/experiment_chain.sh`.  The plain z is what adoptions have
  been read on.
- One full build: `bash scripts/experiment_chain.sh NAME points_with_expected_opponent_threes_late_as_scored "EXTRA
  RATE FLAGS"`, 50 to 75 minutes, log `outputs/NAME_chain.log`.  It waits while the morning job runs.
- A Box Adj input or setting is read first from the saved sums, in minutes
  (`scratch/2026-11-09_improvements/box_adj_weights.py`, `scratch/2026-11-05_second_stage/zones_screen.py`), then
  confirmed by a full build.  Any number per player is scored on the within-season test in minutes from
  `outputs/second_prior/zones139_players/` (`scratch/2026-11-10_boost_vs_line/player_sums.py`, `boost_vs_line.py`).
- Register a reading in DECISIONS.md before any result.  Every experiment gets a row in `experiments/runs.csv`
  (`scripts/checks/101_log_run.py`), mirrored to the sheet "OpenRAPM experiments", tab Experiments, written at the first
  free row after the last, never appended.
- Report in four parts: what changed, the result, the 2026 top 20, the owner's call.

## Leads, none started

- **The Power table from half a season to three quarters.**  The straight line between those two points passed its
  rule by a hundredth of a z and loses 2017-2026 to a fit at the day.  Read it again before the season in progress
  gets there, about the middle of January 2027, with weights fitted at 62.5% as the candidate
  (`scripts/checks/166_power_forecast_refit.py`).
- **Early-season defense.**  2027's defense is 0.60 as wide as its offense among players with 250 or more possessions;
  finished seasons read 0.87, 0.85 and 0.82 by era.  The hustle rates are padded toward the raw rate of players with
  similar possessions, as the box rates were before the early-season fix (`data/dashboard_rates.py`).
- **The ridge penalty**, 13,037, set on the year-over-year test in September and never read on the within-season
  test; the owner's EM idea.
- **Numbers fitted once and since overtaken**: the width settings; WOSA's 30 points a win; the 0.25 of opponents'
  three-point luck kept; `lgb1_tune2`, tuned before Box Adj existed.
- **2027's play-by-play** forces 0.60 possession switches a game against 0.30 over 2026's first 146.
- **Three neutral-site games of 2024** carry a home team in the game log: 0022301229, 0022301230 and 0022300527.
- **The other ranked paths of 2026-11-18, none started**: three-point luck out of the offense's target; early-season
  defense, the hustle rates' padding first; the ridge penalty on the within-season test and the owner's EM idea;
  lineup terms; lineups against the league's official minutes.  The plan file has what the record says of each.
- **The published Box Adj line** is fitted on `rebuilt_base`'s held-back games, pass 1 of README.md's recipe, on the
  default list of inputs, the one without age, so a fresh build repeats it.
- **Check scripts that cannot run on today's build as they stand**: `155_input_screen.py`, whose reference is
  creation110; `152_decider_tune.py`, whose pipeline has no Box Adj; `156_shrink_refit.py`, `159_power_next10.py` and
  `166_power_forecast_refit.py`, which name `fade141`'s tables and season-so-far folders, deleted and not rebuilt.

## Commands a session runs

    .venv/Scripts/python -m pytest -q                        # every test, about 2 minutes
    uvx ruff@0.17.0 check .                                   # the lint check, at the version GitHub pins
    PUBLISH=0 bash scripts/daily_update.sh                    # the morning job, nothing published, 12 minutes
    bash scripts/publish_check.sh                             # before any push to main
    bash scripts/experiment_chain.sh NAME points_with_expected_opponent_threes_late_as_scored "EXTRA RATE FLAGS"
    .venv/Scripts/python scripts/checks/151_wowy.py --systems=poly152,noise_poly152,NAME --ref=poly152 --tag=NAME
    .venv/Scripts/python scripts/checks/101_log_run.py --name=NAME --exp=N --idea=owner --verdict=pending --changed="..."
    OPENRAPM_WRITE_PUBLISHED=1 .venv/Scripts/python -m openrapm build      # a full build of the published tables

## The rulings that bind

1. One rating per player per season, from that season's games only, regular season and playoffs.
2. Single year or bust: a player's own other seasons may not reach his rating.  Model coefficients may be learned from
   other seasons.
3. Never train on the current season until its Finals are over.
4. The consensus is a sanity check, never a fitting target.
5. Each season is centered at possession-weighted zero per side.
6. WOSA reads the regular season alone.

## How the work is done

- Implement the owner's ideas or propose new ones; one experiment at a time unless the owner says otherwise.
- Never thrash the machine: several processes at once are fine while they fit its 12 threads and 32 GB.  When a full
  build is stopped, stop its python children too.  Never edit `scripts/experiment_chain.sh` or `src/` while a build
  runs from the same checkout: each new python process imports the code as it is then.
- Commit every piece of work; never push or publish without the owner's word, but for the morning job.
- Movement in points per 100, never rank places; under 0.1 is nothing.
- A proof that a change moves no number is a byte comparison with both sides built the same way.
- Code that lost its test is removed and kept at an archive tag; the decisions record keeps naming it.

## Traps that cost a day

1. `defense` in the ratings tables is points allowed, negative good; `rating_def` is positive good.
2. A season-total input leaks into the within-season folds: whole-season inputs read z -31.
3. A long bash heredoc fails in this shell: write the script to a file first.  And a doubled backslash typed in a
   heredoc arrives as one, so a regular expression written there loses its escapes.
4. A background job is stopped after its limit: long runs save as they go and resume.
5. A year-over-year gain can be width: read it with each side's width matched to the incumbent's.
6. `--config` and `OPENRAPM_CONFIG` do not move the root, which comes from where the code sits: a scratch config needs
   absolute paths.  A product build's WOSA processes start without `--config`: use `OPENRAPM_CONFIG`.
7. A finished season's stints on disk differ from a rebuild in the expected-makes columns by 8e-11, the shot curve
   having been fitted in memory through another config: compare two builds, not a build with the disk.
8. The job's log is written in the console's code page: a print of a name with ć or č from a plain script stops it.
9. Python's `urllib.robotparser` matches a crawler's name anywhere inside a longer one, so it reads LinkedInBot as the
   AI crawler "nbot" and bars it; crawlers match the whole name (RFC 9309), and `tests/test_site_pages.py` reads the
   file that way.
10. A config file without `matchup_defence_few_possessions: padded` makes Box Adj's two matchup inputs as counted,
    not padded as the shipped line was fitted, and says nothing: the side configs under `scratch/` written before
    2026-12-09 lack the key.  `tests/test_settings.py` pins it in `config.yaml` alone.
11. More in DECISIONS.md, "The measurement traps".

## Verify you are where this file says

    .venv/Scripts/python -m pytest -q        # every test passes or skips; 1 expected failure
    uvx ruff@0.17.0 check .                  # clean
    cat outputs/daily/last.txt               # the last morning: published, nothing new, or FAILED
    gh run list --repo bbstats/openrapm --branch main --limit 3      # GitHub's tests on main: success
