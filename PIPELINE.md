# How the ratings are built

The data commands turn the NBA's play-by-play into stints and a season panel; the model turns those into one rating
per player per season. This file gives, for each part, what it is for, what it reads, what it writes, the command, the
settings with the experiment in `notes/DECISIONS.md` that chose them, and the code. Terms are defined in
`GLOSSARY.md`. Every setting's value lives in `src/openrapm/settings.py`; this file names it and says why.

Two words used throughout:

- **stint**: a stretch of play with the same ten players on the court. A row of every regression here is one stint
  seen from one side: five players on offense, five on defense, the points per 100 possessions the offense scored,
  weighted by the stint's possessions.
- **rated season**: the season whose ratings are being built. Each season is rated from its own games only; other
  seasons may teach the models' coefficients, never a player's rating directly.

```mermaid
flowchart TD
    RAW["data/raw/<br/>game logs, play-by-play, box scores<br/>openrapm data ingest"] --> ST["data/stints/, data/shotcurve/<br/>openrapm data stints"]
    ST --> PAN["outputs/season_panel.parquet<br/>openrapm data panel"]
    ST --> S1["Step 1: the label<br/>RAPM over every season but the rated one"]
    S1 --> S2["Step 2: the box-score prior<br/>LightGBM on the season panel"]
    PAN --> S2
    S2 --> BA["Box Adj<br/>a line on teammates, opponents and team shots<br/>outputs/second_prior/TAG/"]
    FO["Held-back games<br/>outputs/within/TAG/<br/>openrapm folds"] --> BA
    BA --> S3["Step 3: the rating<br/>season_ratings_NAME_step3.parquet"]
    ST --> S3
    S3 --> S4["Step 4: the shrink<br/>season_ratings_NAME_step4.parquet"]
    FO --> S4
    S4 --> S5["Step 5: the swap adjustment, off<br/>season_ratings_NAME.parquet, with WOSA"]
    S5 --> SITE["docs/data/<br/>openrapm site"]
```

`openrapm rate` runs steps 1-3 with Box Adj, `openrapm shrink` step 4, `openrapm swap` step 5, and `openrapm build`
all of them in one process (`src/openrapm/commands/build.py`), and at the product setting WOSA after them. Each command
writes its tables once, at the end. `openrapm second-prior` writes the sums Box Adj's line is fitted from, and
`openrapm folds` the held-back games that Box Adj and step 4 are fitted on. `openrapm early-columns` writes the sums
Box Adj's early columns are fitted from.

Every library runs on one thread, so one process keeps one core busy. `openrapm rate --jobs N`, `openrapm folds --jobs
N` and `openrapm wins --jobs N` split their seasons over N processes and give the same numbers
(`commands/parallel.py`); `OPENRAPM_JOBS` sets the default and the experiment chain asks for 4. Never more processes
than free memory holds, 5.5 GB each with 2 GB kept back, at most 5: on a machine short of memory the command runs in
one process.

## The data

| command | writes | read by |
|---|---|---|
| `openrapm data ingest FIRST LAST RS,PO` | `data/raw/`: game logs, play-by-play, box scores, the bio feed | everything |
| `openrapm data stints FIRST LAST RS,PO` | `data/stints/`, `data/shotcurve/` | every model step |
| `openrapm data events FIRST LAST` | `data/event_counts/` | the season panel's play-by-play columns, self-creation and foul counts |
| `openrapm data careers` | `data/raw/careers/`, `data/cache/careers_before.parquet` | the panel's career columns counted from a player's debut; no shipped input reads them |
| `openrapm data hustle-games FIRST LAST` | `data/raw/dashboards/hustle/games/` | the box-score prior's hustle inputs for finished seasons, from 2017 |
| `openrapm data dashboards FIRST LAST` | `data/raw/dashboards/` | the season panel, which stops without them: the tracking files from 2014; and the hustle inputs of the season in progress, season to date |
| `openrapm data tracking-games FIRST LAST` | `data/raw/dashboards/tracking/games/` | no shipped input; experiment 62 tried them |
| `openrapm data matchup-games FIRST LAST` | `data/raw/dashboards/matchups/games/` | Box Adj's two matchup inputs on defense, from 2018 (experiment 149); a finished season from 2018 on stops without its files |
| `openrapm data panel` | `outputs/season_panel.parquet`, with `--so-far` `outputs/season_panel_so_far.parquet` | the box-score prior, Box Adj, similar seasons |
| `openrapm data public-ratings` | `data/public_ratings/` | the Bias page |
| `openrapm data in-progress SEASON` | nothing: exit 0 while the season's Finals are not over, 3 once they are | the morning job |
| `openrapm data check-games SEASON` | nothing: exit 1 naming any game of the log without stints or with the wrong points | the morning job |

Seasons are named by the year they end, 2026 = 2025-26; phases are RS, the regular season, and PO, the playoffs. Every
fetch caches each file, so a stopped run resumes; with `OPENRAPM_OFFLINE=1` a missing file stops the run instead.

### Ingest: the raw files

- **For:** everything else is built from these files.
- **Reads:** stats.nba.com through `nba_api`: each season's game log, LeagueGameLog; every game's play-by-play,
  PlayByPlayV3, and box score, BoxScoreTraditionalV3, per period too when the play-by-play cannot say who started a
  period; api.pbpstats.com's possessions per team-game as a cross-check from 2000-01.
- **Writes:** `data/raw/gamelog/`, `pbp/`, `box/`, `periodbox/`, `pbpstats_games/`.
- **Command:** `python -m openrapm data ingest 1997 2026 RS,PO`. Days for all 37,986 games. `--refresh` fetches the
  game log again, through yesterday in US Eastern time: how the morning job finds the night's games.
- **Code:** `src/openrapm/data/ingest.py`.

### Stints

- **For:** RAPM needs the ten players on the court for every possession: one team's turn with the ball, from when it
  gains the ball until the other team does or the period ends.
- **Reads:** `data/raw/`.
- **Writes:** per season and phase, `data/stints/{season}_{phase}.parquet`: lineups, possessions, points, the
  per-possession counters and the team's shots by zone; `_diag.parquet`, one row of diagnostics per game;
  `_shots.parquet`, each game's shots per shooter; `_names.parquet`. And `data/shotcurve/`: each season's make
  probability by shot distance, fitted on every field-goal attempt of its regular season.
- **Command:** `python -m openrapm data stints 1997 2026 RS,PO`; `--force` rebuilds stints already on disk. About 46
  minutes for the 60 season-phases.
- **Code:** `src/openrapm/data/stints.py` for a season, `data/stint_parser.py` for one game: how a possession ends
  and who is on the court; `data/shot_curves.py`, `data/shots.py`.

### The play-by-play counts

- **For:** the parts of box counts the panel pads beside the counts themselves, and the counts self-creation and the
  foul inputs are made of.
- **Reads:** `data/raw/pbp/`. **Writes:** `data/event_counts/{season}.parquet`, one row per game, player and phase:
  defensive rebounds by the miss they ended, steals by the turnover they took, field-goal points and made threes by
  whether an assist is written beside them, threes from the corner and above the break, blocks by the shot and by who
  got the ball back, stolen turnovers, offensive fouls, assists by the zone of the make; every shot's spot and
  possession situation for self-creation; fouls, goaltends, shots blocked and three-shot trips.
- **Command:** `python -m openrapm data events 1997 2026`; a cached season is read unless `--force`. About 12 seconds
  a season. It prints each season's parts against its box score.
- **Code:** `src/openrapm/data/event_counts.py`, `data/creation_counts.py`, `data/foul_counts.py`.

### The hustle box scores

- **For:** the box-score prior's hustle inputs: screen assists, box-outs, loose balls, deflections, contested shots,
  charges drawn.
- **Reads:** stats.nba.com's BoxScoreHustleV2, one request a game, from 2017, the first season with every player.
  The season in progress reads the league's season-to-date hustle dashboards instead, `openrapm data dashboards`.
- **Writes:** `data/raw/dashboards/hustle/games/<season>/`, one file a game, so a set of held-back games can sum them
  over its fit games alone.
- **Command:** `python -m openrapm data hustle-games 2017 2026`.
- **Code:** `src/openrapm/data/dashboards.py`, `data/dashboard_rates.py`, which pads each rate and sets it against the
  league's: (player per 100 - league per 100) / league per 100.

### The season panel

- **For:** the box-score prior, Box Adj and a player's similar seasons read it.
- **Reads:** the stints, the box scores, the play-by-play counts, the hustle box scores, the roles table
  (`data/cache/roles_RSPO.parquet`: share of team possessions, starts, age, per player-season) and the bio table
  (`data/cache/bio.parquet`: height, weight, draft pick). Its first run builds both tables, fetching the bio feed, one
  request per season.
- **Writes:** `outputs/season_panel.parquet`, one row per player, season and side, offense "O" and defense "D": his
  possessions, 13 padded box-score rates per 100 possessions, role, score state, shot totals, career, body, team, his
  team's record with him on and off the court, the play-by-play parts, the hustle rates and self-creation. It also
  stores each season's design pieces, what a regression design needs from that season's stints, in
  `data/cache/pieces/`, which every later step reuses. With `--so-far 0.25,0.5,0.75`,
  `outputs/season_panel_so_far.parquet`: each season through the day a quarter, a half and three quarters of its
  regular season had been played, the box-score prior's part-season rows.
- **Command:** `python -m openrapm data panel`; an existing panel is kept unless `--force`. Under a minute.
- **Settings:** each rate is padded toward the bin rate, the rate of players with about as many possessions
  (config.yaml `pad_target: poss_conditional`): padded = (n x rate + k x bin rate) / (n + k), with n his possessions
  and k measured per count and season from every player's odd- against even-numbered games. A 200-possession player
  with 2.1 steals per 100, k = 450 and a bin rate of 1.4 is padded to (200 x 2.1 + 450 x 1.4) / 650 = 1.6. The bin
  rate is itself padded toward the league rate by the bin's possessions (config.yaml `pad_bin_target: league`,
  experiment 127): early in a season a bin's rate rests on a few dozen steals, and with it padded the ratings built
  from a tenth of a season predict the rest better in every era.
- **Code:** `src/openrapm/data/panel.py`, `box_rates.py`, `on_court.py`, `data/roles.py`, `data/bio.py`,
  `data/careers.py`, `data/designs.py`; `features.py` says what every column means.

## Step 1: the label (`rapm.py`)

- **For:** the box-score prior needs something to learn: each player's RAPM over every season except the rated one,
  one number per player per side for those seasons together.
- **Reads:** the designs of every season whose Finals are over, one per target.
- **Writes:** nothing on disk; the labels go straight to step 2.
- **How:** each season's weighted least-squares normal equations are added up once (`SeasonSums`), so leaving a
  season out is one ridge solve on the other seasons' sums, not thirty refits. A player needs 100 possessions to get
  a label.
- **Settings:**
  - the targets, one per side: offense `points_with_expected_free_throws`, made free throws replaced by the shooter's
    padded expectation; defense `points_with_expected_opponent_threes_late_as_scored`, the same with three quarters
    of the shooters' three-point luck taken off, except that a three of a period's last two seconds counts as it
    happened, since heaves go in 15-16% of the time (`notes/DECISIONS.md`, "What was settled", and experiment 95).
  - penalties 40,000 on offense and defense, 0 on the context columns ("Choose a training target's penalty on the
    end-to-end score", 2026-09-12). With 40,000, a player with 54,000 possessions keeps 57% of his raw impact and one
    with 2,600 keeps 6%.
  - the defensive label is un-shrunk, the offensive one is not (experiment 22): label = beta / max(s, s_cap) +
    (1 - s / max(s, s_cap)) x m(tier), with s = n / (n + 40,000), s_cap the same at 4,444 possessions, and m(tier)
    the un-shrunk level of his possession tier: 0-500, 500-1,500, 1,500-4,444, 4,444 and more. Un-shrinking both
    sides made the order within each side worse; un-shrinking defense alone passed every check.
- **Code:** `src/openrapm/rapm.py`; the design in `design.py` and `data/designs.py`; the targets' shooting
  adjustments in `data/shots.py`.

## Step 2: the box-score prior (`box_prior.py`)

- **For:** a player with few possessions has little evidence of his own; his box score says most of what is known
  about him.
- **Reads:** step 1's labels; the season panel, through `data.panel.trainable_panel`, which drops any season still
  being played; the part-season panel; `params/booster_params_lgb1_tune2.json`.
- **Writes:** each player's prior per side for the rated season, handed to Box Adj. With `--save-models NAME`, every
  rated season's boosters, the fitted LightGBM models, to `outputs/prior_models_NAME.pkl`, which `openrapm folds` and
  `openrapm second-prior` read.
- **How:** each player's training rows are his career row, his box score averaged over every season he has outside
  the unseen ones, and a chunk row for every run of 1, 2 and 3 consecutive seasons, all carrying his career label;
  two inputs say how much evidence a row rests on, `row_possessions` and `row_seasons`. Players are sorted by label
  and assigned to five player folds 0,1,2,3,4,4,3,2,1,0,..., and each player's prior comes from the booster fitted
  without his fold, so it cannot have learned his box score and returned his own label. Ten such sets of boosters,
  each on a resample of the players, are averaged. The boosters are then asked about the rated season's own box
  score.
- **Settings:**
  - the inputs, `hustle_no_three_pct_self_creation_no_body`, 17 on offense and 16 on defense,
    `features.FEATURE_SETS`: the season's box score and role, the hustle rates, and on offense self-creation
    (experiment 110). No career counts (experiment 59) and no on-court plus-minus (experiment 45), so the prior reads
    only the rated season; three-point % is off the offense (experiment 77); no height or weight, only what happens on
    the court (experiment 150, adopted 2026-12-11).
  - chunk sizes 1, 2 and 3 (experiment 3).
  - part-season rows (experiment 107): each training season so far at a quarter, a half and three quarters of its
    regular season, one chunk row each, its `row_seasons` its share of the season, so a season in progress is rated
    with `row_seasons` that day's share; `--part-season-rows ""` trains without them.
  - five player folds ("The SPM memorises long-career stars, and the out-of-player prior removes it", 2026-09-14).
  - LightGBM's settings, `params/booster_params_lgb1_tune2.json`, chosen by the within-season WOWY test itself:
    `scripts/checks/152_decider_tune.py`, 100 trials of Optuna's Gaussian-process sampler on ten seasons with the
    year-over-year test as a hard limit (experiment 76). Straight-line leaves on both sides, small trees and slow
    learning: the offense's trees are two splits deep, so its prior is close to a straight line in the box score.
  - the training weight in its own column, `row_weight` (experiment 46).
  - 10 bags (experiment 78): bag k on a resample of the players at LightGBM seed k, a player drawn n times keeping his
    rows at n times their weight; a player's prior is the mean of the ten answers (`--bags`). One booster gave a
    within-season reading about 0.03 apart from seed to seed.
- **Code:** `src/openrapm/box_prior.py`, `features.py`.

## Box Adj (`second_prior.py`, `rating_line.py`)

- **For:** a box score depends on the other nine players on the court. Beside good shooters a passer's assists come
  easier; against bench units a bench player's points come easier. Box Adj corrects each player's box-score prior
  for who he played with and against, and step 3 pulls the season's RAPM toward the corrected number. On the site it
  is the Detail view's Box Adj column; in the code, "the second prior".
- **Reads:** step 2's boosters, the rated season's stints and season panel, and the line's sums,
  `outputs/second_prior/<TAG>/`.
- **Writes:** each player's prior per side, handed to step 3; the build records Box Adj's part of it as `box_adj_off`
  and `box_adj_def` in the tables.
- **How:** one straight line per side over 60 inputs, 58 in a season before 2018, and every product of two of them,
  1,830 more (last below), every one from the rated season:
  - his box-score prior on this side and on the other;
  - eight context numbers: his teammates' and his opponents' offensive and defensive box-score priors,
    possession-weighted, with him on the court and on the bench, each padded toward his team's level;
  - his 13 box rates, share of team possessions, share of games started, garbage-time share, and his height and
    weight estimated from his play-by-play counts (below); not his listed height and weight or his age, which no
    rating reads (experiments 150 and 142);
  - his team's shots made and missed by zone with him on the court and off it, on defense the opponents': the rim, 3
    feet or closer; short mid, to 13 feet; long mid, to the line; three, to 26 feet; long three, 27 feet or more;
    and free throws, offensive rebounds and turnovers;
  - on defense alone, his offensive rebound share of his rebounds, and his share of his team's possessions in the last
    five minutes of the fourth quarter or overtime with the margin within 5 less his share of all of them, padded by
    50 such team possessions (experiment 143); both read 0 on offense, a column the line weighs 0;
  - on defense alone, from the league's per-game matchup box scores, which say who guarded whom, 2018 on (experiment
    149, adopted 2026-12-09; `data/matchups.py`): how much more his own man creates than the average attacker of the
    fives he defended against, in self-created shots per 100, and the turnovers his attackers committed against him
    over what their rates against everyone else expect, per 100 matchup possessions. Both are padded toward the
    average of players with about as many matchup possessions, that average itself padded toward the season's
    (config.yaml's `matchup_defence_few_possessions`, `padded`), and both read 0 on offense. A season before 2018 has
    no matchup box scores: its line is solved without the two (`second_prior.missing_columns`), so its ratings do not
    read them.
  - his height and weight estimated from his play-by-play counts (experiment 151, adopted 2026-12-11; `data/panel.py`,
    `features.BODY_ESTIMATE`): a straight line from 38 counts per 100 possessions, among them putback attempts, his
    shots blocked, blocks by where the shot was and loose-ball fouls, to the listed height and weight, fitted by least
    squares weighted by possessions on finished seasons, the counts and the listings centered on their season. A
    player's number comes from the line fitted without his player group, `player_id % 5`, and without the rated
    season and the seasons within one of it, so his own listing never reaches his own estimate: the listings are only
    what the line is fitted to. `openrapm data panel` writes the lines beside the panel, `body_estimate.json`, and a
    fold or a season so far applies them to the counts of its own games; config.yaml's `panel_body_estimate` fills
    the columns.
  - every product of two of those inputs, squares among them (experiment 152, adopted 2026-12-25;
    `second_prior.with_products`): each input put at mean 0 and standard deviation 1 over the players being rated and
    held inside 3 standard deviations, then multiplied. Example: the turnovers a player forces on his own man times his
    defensive rebounds, whose weight is negative, so forced turnovers count for less on a big man. The products are
    solved with the 60 under a penalty of their own, 3.2 for every 1,000 of them (`rating_line.HeavyColumns`).

  Every input is centered on the season's possession-weighted average. Each team's possession-weighted total is held
  at its box-score part's, so the line only moves credit between teammates. The weights are fitted on held-back games
  through the ridge: a rating is a straight line in its prior, so the within-season WOWY test's error is a quadratic
  in the weights, and the sums `openrapm second-prior --target rating` writes give that error at any weights
  (`rating_line.py`). Both ends are solved together, each input scaled to one standard deviation, penalty 1e-4 times
  the mean diagonal. A season of the line's sums counts 0.5 to the power of its distance from the rated one over 8
  seasons.
- **Settings:** `PriorSettings.second_prior`, the sums `poly152_line`; `second_prior_inputs`,
  `context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred` (experiments 134, 139,
  142, 143, 149, 150, 151 and 152);
  `second_prior_team_totals`, `held`
  (experiment 81);
  `product_share`, 1, the products' weights as solved (experiment 155, `--product-share`);
  `second_prior_halflife`, 8 (experiment 141). The line trains on finished seasons only, at the test setting without
  the rated season's neighbors. `--second-prior ""` reads the box-score prior alone.
- **The shipped sums:** since 2026-12-25, `openrapm second-prior --models oncourt150_base --folds
  est151a_base_early,est151a_base_within --tag poly152_line --target rating --inputs
  context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred`, on the held-back games of experiment 150's
  base, the box-score prior without height and weight and without Box Adj, its folds' player files carrying the
  estimate (`scratch/2026-12-10_body_estimate/build151.sh`). The files on the disk were added up from the same folds'
  per-player sums (`scratch/2026-12-24_trees_on_line/line152.py`); the command's own 2019 agrees to 1.4e-7.
- **The Detail view's split:** `PriorSettings.box_first` takes the Box score column from the line's fit on his own
  stats' inputs alone, `rating_line.first_stage`, and Box Adj is the rest of the same prior. No rating reads the
  split.
- **Early in a season** (`early_columns.py`; experiment 146, adopted 2026-12-01; notes/DECISIONS.md, "The two
  early-season fixes built into the package, switched off" and the sections under it): the line is fitted on folds
  that rate a season from three quarters of its games, and read on a season's first weeks it takes a share of
  possessions made small by missed games for a small role.  A season in progress short of three quarters is rated on
  its line plus early columns: an input times the fade g(share) = 1 - share / 0.75, share the part of the regular
  season played.  The shipped set, `early_columns_set` `missed_games`, is one column, the offense's missed-games gap:
  a player's share of his team's possessions in the games he has played less his share of all of them.  Its weight is
  fitted beside the season's line, the line held as fitted (`rating_line.beside_held`), on folds that rate each
  season from its first tenth, quarter and half (`openrapm folds --cut`, then `openrapm early-columns`); the shipped
  sums are `PriorSettings.early_columns` `poly152_so_far`, 10 GB on the disk, read one at a time.  The Detail view shows it in the Box score column.  A
  finished season never reads it, and `--early-columns ""` reads none.  Not shipped: `twos_and_missed_games`, which
  also counts the offense's made and missed twos for less early; through the real build that gained beside the gap
  only in a season's first tenth.
- **Code:** `src/openrapm/second_prior.py`, `rating_line.py`, `early_columns.py`, `commands/second_prior.py`,
  `commands/early_columns.py`, `data/second_prior_files.py`.

## Step 3: the rating (`prior_rapm.py`)

- **For:** the season's own games decide how far each player moves from his prior.
- **Reads:** the rated season's designs, both targets, and Box Adj's priors.
- **Writes:** `outputs/season_ratings_NAME_step3.parquet`.
- **How:** minimize the sum over rows of w (y - Z r - C gamma - s_O P_O - s_D P_D)^2 + 13,037 (|r_O|^2 + |r_D|^2),
  with w the row's possessions, y its points per 100, Z the players' columns, r their coefficients, C the context
  columns and gamma their coefficients, and P_O and P_D the five offensive and five defensive priors on the court,
  summed; the prior scales s_O, s_D and gamma are not penalized. A rating is s x prior + r. The offense half of the
  table comes from the fit on the offense target, the defense half from the fit on the defense target. Then each
  season and side is centered: the possession-weighted mean rating is 0. 2026's prior scales are 0.84 on offense and
  0.71 on defense.
- **Settings:**
  - penalty 13,037 on both sides, one value for every season (experiment 2 of 2026-09-14 evening).
  - the season in progress holds its prior scales at the mean of the 8 nearest finished seasons' through a quarter of
    its regular season, then moves on a straight line to its own fitted scales at three quarters (experiment 109):
    fitted on a season's first games they swing.
- **Command:** `python -m openrapm rate` runs steps 1-3; `--seasons 2026` rates one season, whose values equal the
  2026 rows of a thirty-season run.
- **Code:** `src/openrapm/prior_rapm.py`, `commands/build.py`.

## Step 4: the shrink (`prior_shrink.py`)

- **For:** scored on games the rating never saw, neither part of a rating holds up at face value: the prior's part
  is too wide and the games' part too narrow. Each part is multiplied by what the held-back games say it is worth.
- **Reads:** a step-3 table; the held-back games in `outputs/within/TAG/`.
- **Writes:** `outputs/season_ratings_NAME_step4.parquet`, and every season's multipliers in
  `outputs/csv/season_ratings_NAME_step4_multipliers.csv`.
- **How:** two layers. Each part is split into the player's team mean and his deviation from it. The team means take
  four multipliers per season, the prior's part and the games' part on offense and defense, from one weighted
  least-squares fit on the held-back team-games; the deviations take four of their own, fitted on the held-back stints
  within games. Then each season is centered again. In the published tables of 2026-11-16 the team layer multiplies
  the prior's part by 0.600 to 0.707 on offense and 0.629 to 0.799 on defense, the games' part by 1.292 to 1.439 and
  1.224 to 1.309; the within layer the prior's part by 0.754 to 0.816 and 0.706 to 0.811, the games' part by 1.131 to
  1.507 and 1.043 to 1.477.
- **Settings:**
  - the method (experiment 33b), with the games' part multiplied too (experiment 65,
    `ShrinkSettings.free_games_part`) and the two layers (experiment 106, `within_team_layer`).
  - the defense factor: both defensive multipliers times 0.8687 before 2017 and 0.8875 from 2017; the within layer
    times 0.7619 on offense and 0.9738 on defense (experiment 152, `defence_factors` and `within_factors`).
  - the held-back games `poly152_early,poly152_within`, experiment 152's, seasons 1997-2026 pinned
    (`folds_tag`, `fold_seasons`): every adopted build brings its own.
  - each season's multipliers from the 8 fold seasons nearest it (experiment 55, `nearest`).
  - each multiplier read to a full season: fitted again on sets holding back a tenth of the games, `poly152_k10`, and
    read off the straight line through the two holdout sizes at nothing held back, because a fold's ratings are built
    from part of a season and the published ones from all of it (experiment 101, `extrapolate_folds_tag`).
- **Command:** `python -m openrapm shrink --base season_ratings_NAME_step3`.
- **Code:** `src/openrapm/prior_shrink.py`, `data/within_folds.py`.

## Step 5: the swap adjustment (`swap_adjust.py`), off

- **Off since experiment 82**, adopted 2026-10-20: `SwapSettings.applied_share` is 0, which leaves step 4's ratings
  exactly as they are. Its lesson moved into Box Adj, which learns from the same lineup comparisons before the ridge,
  where a player's games can argue with it. The step stays in the build; `--applied-share 0.5` runs it as it shipped
  until then.
- **What it did:** a type model, a ridge regression of each lineup swap's unexplained result on the difference of the
  two swapped players' standardized box-score, role and body numbers, predicted which kinds of player the ratings gave
  too much or too little credit; half of it was applied, each team's total given back by its own players in
  proportion to their possessions, and the spread inside teams held to step 4's. A lineup swap is two lineups of one
  team that share four players.
- **Command:** `python -m openrapm swap --base season_ratings_NAME_step4`.
- **Code:** `src/openrapm/swap_adjust.py`, `swap_test.py`, the lineup swaps.

## The product setting and the test setting

`--setting product`, the default, builds the published ratings. `--setting test` builds the table the
year-over-year test scores: that test predicts the seasons either side of the rated one, so nothing fitted for a
season may have seen them.

| | product | test |
|---|---|---|
| step 1's labels and step 2's training rows leave out | the rated season | the rated season and the seasons either side |
| Box Adj's line trains on finished seasons but | the rated season | the rated season and the seasons either side |
| step 4's multipliers are fitted without | the rated season's held-back games | those of the rated season and its neighbors |
| default table | `outputs/season_ratings_product.parquet` | `outputs/season_ratings_test.parquet` |
| used by | the site | the year-over-year test |

Both settings live in `src/openrapm/settings.py`, `PRODUCT` and `TEST`. A rating pass takes about 3 minutes a season
a process; the full product build of 2026-11-10, 31 seasons and WOSA's regular-season ratings, took 12,792 seconds in
one process.

## The held-back games

Box Adj and step 4 need the ratings' misses on games they never saw. Misses on the neighboring seasons would teach
them that a peak season comes back down the year after, so the misses come from the season's own games, held back.

- **What:** each season's games, regular season and playoffs, are assigned at random to four folds, three times over:
  twelve folds a season. For each fold the season is rated from the other three quarters, the fit games, with every
  input rebuilt from those games alone and the saved boosters answering for the rebuilt rows, and scored on the fold,
  the held-back games.
- **Commands:** the boosters first, then the folds:

  ```bash
  python -m openrapm rate --setting test --seasons 1997-2026 --name mine --save-models mine
  python -m openrapm folds --models mine --base season_ratings_mine_step3 --seasons 1997-2016 --tag mine_early
  python -m openrapm folds --models mine --base season_ratings_mine_step3 --seasons 2017-2026 --tag mine_within
  python -m openrapm folds --models mine --base season_ratings_mine_step3 --seasons 1997-2026 --tag mine_k10 --folds-per-repeat 10
  ```

  The last holds back a tenth of the games, ten folds a repeat: step 4 reads each multiplier to a full season through
  it. The 120 folds of ten seasons took 12 minutes on 2026-11-10.
- **Checks:** each season rebuilt from all of its games must equal its row of the base table before any fold is
  rated (`--reproduce-only` runs only this), and every fold's leak checks are written beside it and stop the run when
  one fails. `notes/WITHIN_SEASON_LEDGER.md` lists every input, what it is built from, and its check.
- **Writes:** `outputs/within/TAG/`: `folds_<season>.parquet`, game to fold; `players_*.parquet`, each player's
  rating and its parts, whole season and per fold; `test_*.npz`, the held-back team-games; `fold_*.json`, each fold's
  error and leak checks.
- **The season so far:** `openrapm folds --cut SHARE` rates each season instead from its regular-season games through
  the day SHARE of them had been played, every input rebuilt from those games, and scores it on the rest of the season,
  playoffs included: one fold a season. Step 4 never reads these; check 151 and check 166 do.
- **Code:** `src/openrapm/commands/within_season.py`, `data/within_folds.py`.

## The ratings' standard errors (`rating_error.py`)

- **For:** how far a rating would land from the one shown had the season's games come out as another draw of the same
  schedule. No rating moves.
- **Reads:** the held-back games with a tenth held back, `outputs/within/poly152_k10/`, and each season's published
  step-4 multipliers; for the season in progress, its own set, `outputs/within/daily_k10/`.
- **Writes:** `outputs/rating_errors_product.parquet`: player_id, season, se_off, se_def, se_total, repeats.
- **How:** the delete-a-group jackknife over games. Each of a season's 30 folds is the season rated without a tenth of
  its games, every input rebuilt from the games kept, then shrunk with the season's published multipliers. For each of
  the three repeats, se^2 = 9/10 x the sum of squares of the ten ratings about their mean; the three are averaged. A
  player whose every game fell in one fold has no rating there and that repeat is left out for him; with no complete
  repeat he has no standard error.
- **What it holds and leaves out:** it holds the games' noise in everything a rating reads from them, the box score,
  Box Adj and the ridge. It leaves out how far the box-score prior can miss a player whatever games are played, so the
  distance from a player's true value is larger.
- **Sizes, 1997-2026:** a player with 1,500 or more offensive possessions reads about 0.55 on offense, 0.55 on defense
  and 0.80 on the total; under 250 possessions the total reads 1.5. More of it comes from the prior's part than from
  the games' part: 0.47 against 0.40 on offense, 0.49 against 0.30 on defense.
- **The check:** the same jackknife on the quarter-held-back sets, four ratings a repeat, reads 6 to 8% smaller in
  every era, because a rating from three quarters of the games leans more on its prior.
- **The season in progress:** `openrapm folds --in-progress` rates it 30 more times as its build rates it, by that
  build's own boosters (`openrapm build --save-models`): the boosters told the share of the regular season played, the
  prior scales held and blended by it. The season so far rebuilt game by game sits within 0.16 of the published rows
  (2026-11-26; the median 0.01), because the build reads the season's hustle counts from the league's season-to-date
  dashboards and a fold can only sum the games it keeps; the command stops past 0.5.
- **Commands:**

  ```bash
  python -m openrapm errors                                    # 1997-2026 from poly152_k10, 22 seconds
  python -m openrapm folds --models daily --base season_ratings_product_step3 --seasons 2027 --tag daily_k10 \
      --folds-per-repeat 10 --in-progress                      # 2 minutes on 2026-11-26
  python -m openrapm errors --seasons 2027 --folds daily_k10
  ```

- **On the site:** `openrapm site --openrapm-decomposition` reads the file when it is beside the ratings table and
  ends each row of `decompose_openrapm.json` with [offense, defense, total] and of `ratings_list.json` with the
  total's; without the file the two are as before. The Ratings page shows the total's beside Total and, in Detail,
  the shown side's beside its rating.
- **Code:** `src/openrapm/rating_error.py`, `commands/errors.py`, `commands/within_season.py` (`in_progress_run`),
  `commands/site.py`, `docs/index.html`.

## Wins over starter average (`wins.py`)

- **For:** the owner's MVP score: how many regular-season wins a player added to his team over an average starter.
  No published rating moves.
- **Reads:** each season's regular-season stints and each player's rating from that regular season alone. A season
  in progress reads the latest finished season's win model and its own everything else; nothing is fitted on it.
- **The lock:** WOSA is locked when the regular season ends (the owner, 2026-11-02). A finished season is rated from
  its regular-season games through the code a season in progress goes through, step 4 as shipped, into
  `outputs/season_ratings_NAME_regular.parquet`. A season in progress keeps its own rows until its first playoff game,
  each morning stores them, and after that game the last rows stored stand. Box Adj's lineup rows are cut to the
  regular season too (`WinsSettings.phases`).
- **Writes:** columns at the end of the final table, `wosa_off, wosa_def, wosa_pace, wosa, pace_effect, leverage,
  starts_rs, minutes_rs` among them, and `outputs/csv/wins_NAME_seasons.csv`, each season's starter average and win
  model. Step 3's and step 4's tables are untouched.
- **Who the site shows it for:** players with at least the median offensive possessions of every player in the season's
  table, those under the site's 60 counted (the owner, 2026-12-03). The site's files hold null for the rest, total and
  sides, and the page a dash; the table keeps every value (`commands/site.py`, `wosa_minimum`).
- **The bar:** the mean rating of the 150 players with the most regular-season starts, minutes breaking ties. A
  start is being in a game's opening stint.
- **The win model:** P = Phi((lead kept x margin + home edge x share left) / spread), fitted on each finished season.
  The share of a lead that lasts is a line in the share left, 0.93 at the end and 0.74 at the half in every era; the
  spread is measured by time left.
- **Leverage:** what a point moves that chance by, read at the stint's starting margin, used as a weight inside each
  game: a stint's leverage over its own game's mean, so every game carries the same total weight. Causing a blowout
  costs nothing, and closing one earns nothing. About 2.3 late in a close game, 0.03 in garbage time.
- **Points per win:** 30 (`WinsSettings.points_per_win`), the rate at which teams' records follow their lineups'
  weighted rating points: 28.7, 28.9 and 30.4 by era.
- **Pace:** a ridge regression of each stint's possessions per 48 minutes on the ten players, weighted by seconds,
  regular season only, penalty 30,000, stints under 15 seconds left out. The extra possessions are valued at the
  margin his lineup would have with an average starter in his place.
- **Command:** `python -m openrapm wins --name NAME`; `--rebuild-regular --jobs 4` rates the regular seasons first,
  about 4 minutes a season a process, and a stopped run goes on from the seasons it finished. `build` at the product
  setting runs it; the test setting's tables get no wins.
- **Code:** `src/openrapm/wins.py`, `commands/wins.py`, `settings.WinsSettings`; `scripts/checks/157_wins_model.py`
  and `158_high_leverage.py` checked the win model and found no own play on high-leverage possessions.

## The Power page (`power_forecast.py`)

- **For:** each team as it has played lately, as one rating per side.
- **Reads:** the published ratings of the season in progress; its stints and game log; `params/power_forecast.json`.
- **How:** every player's current rating times his share of the team's possessions over its last 10 games, summed
  over the team: a blowout possession counts half, and each of the 5 latest games counts double the 5 before. Each
  player's rating is shifted so the average team reads 0. That is Power. The page's one rating is Power times a
  multiplier, plus the team's last-10 stats times their weights: attempts per 100 and makes over expected from five
  zones, offensive rebounds over expected, turnovers, free-throw attempts and makes over expected, each centered over
  the 30 teams; on defense its opponents'. Each side's multiplier is one smooth curve over the regular season, high early
  and level later: 1.58 on offense and 2.24 on defense at 10% of it, 1.05 and 1.25 at half. The stats weights are fitted at
  six points of it and read on the straight line between; the stats help a forecast of the next 10 games early and are
  out from half the season on. Both are in `params/power_forecast.json`.
- **Writes:** `docs/data/power.json`. The tab is hidden until every team has played 8 games.
- **Command:** `python -m openrapm site --power --power-forecast`. After a new build of the ratings, refit the
  weights: `scripts/checks/172_power_smooth_weights.py`, then with `--write`.
- **Code:** `src/openrapm/power_forecast.py`, `data/power_files.py`, `commands/site.py`, `docs/power.html`; checks 159
  to 166 hold every number.

## Similar seasons, on a player's page (`similarity.py`)

- **For:** under a player's seasons on the ratings page, the 10 player-seasons of other players most similar to one
  of his seasons, his latest unless another is picked from the list beside the heading (the owner's design,
  2026-10-12, shown on a Similarity page of its own until 2026-12-07; the owner then: "default to current season most
  similar but a drop-down to pick other seasons").
- **Reads:** the ratings table, each player-season's final rating and the season's games' part, `u_off` and `u_def`,
  and the season panel's inputs of the `no_career_counts_no_body` set, both sides: no height or weight since
  2026-12-11 (the owner, 2026-12-10: "Yes, out of Similarity too (Recommended)").
- **Writes:** `docs/data/similarity/player_seasons.json`, the pool, and one file per season, each player-season's 10.
- **How:** the pool is every player-season with 1,000 or more offensive possessions in a season whose Finals are
  over. Each of the 29 inputs is standardized on the pool, and two player-seasons are as similar as the straight-line
  distance between their standardized inputs is small. Every season of the player is left out of his list. A
  season in progress joins once its median player shown has 500 offensive possessions.
- **Command:** `python -m openrapm site --similarity`, about half a minute. The inputs include the final ratings, so
  the files are rebuilt after every ratings build; the morning job does it on a morning a finished season's rating
  changed.
- **Code:** `src/openrapm/similarity.py`, `commands/site.py`, `docs/index.html`; `docs/similarity.html` sends old
  links to the player's page.

## The player-season page (`stat_credit.py`)

- **For:** one player's season with every stat on a row of its own, what it adds on offense, on defense and in total, the
  stats grouped under subtotals, then one number, "Total RAPM adjustment", then the rating (the owner, 2026-12-28: "a
  player level breakdown of any season they played", "HYPER-CLEAR about what stats contributed to their total"). A
  click on a season on a player's page opens it. No rating moves.
- **Reads:** the build's boosters and Box Adj's line, `outputs/prior_models_<NAME>.pkl`; the ratings table, its step-3
  table and step 4's multipliers; the season's panel rows, stints and matchups.
- **Writes:** `outputs/stat_credits_product.parquet`, a row per player, season and stat; then
  `docs/data/player_seasons/<season>.json`, which the page asks for one season at a time, and
  `totals.json` beside them, every group's total, which the Ratings page's Detail view shows.
- **How:** each stat's points are Shapley's: what the prior moves by when an average player of the season is handed his
  stat, averaged over every order the stats can be handed over in and over the season's players, each counted by his
  possessions. LightGBM's own SHAP refuses trees whose leaves hold lines, so the sums are written out leaf by leaf; Box
  Adj's products of two inputs have a closed form, half of each product to either input. The box-score prior's part
  goes on through Box Adj, and every stat's column goes through the team totals, the prior scale and the shrink as the
  rating does. Steals are an input alone and inside steals plus blocks, so they fill two rows.
- **Total RAPM adjustment:** the rating less the sum of his stats. It is the games' part, against the average player as
  every stat is, so it differs from On adj + Off adj + Team SOS by one constant a season and end, 0.00 to 0.09; and it
  holds what is left when different boosters answered for two players, 0.04 an end at most past 1,000 possessions.
- **Guards:** `stat-credits` writes nothing unless the saved boosters and line give back their own priors on today's data
  and every player's stats add up to the published prior part within 1e-8. `site --player-seasons` leaves out, and
  names, a season whose stats are not the published ratings', and refuses an input with no row of its own. The page shows
  a table only when the file's ratings are the list's.
- **After a build of every season:** save its boosters with `openrapm build --save-models NAME`, then the two commands.
  The morning job does both for the season in progress.
- **Commands:**

  ```bash
  python -m openrapm stat-credits --models NAME                # about a minute a season on one thread
  python -m openrapm stat-credits --models daily --seasons 2027
  python -m openrapm site --player-seasons
  ```

- **Code:** `src/openrapm/stat_credit.py`, `commands/stat_credits.py`, `commands/player_seasons.py`,
  `docs/player-season.html`.

## The Bias page (`bias.py`)

- **For:** for the season the pages open on, where OpenRAPM rates players higher or lower than a consensus of three
  outside rating systems does, stat by stat, "vs consensus" (the owner's design, 2026-11-05), and than games the
  ratings never saw do over the last 10 finished seasons, "vs game results, last 10 seasons" (the owner,
  2026-11-24: "Held-back, drop ’27", once the in-sample game-results columns were found to locate no error).
- **Reads:** the ratings table; the season panel's rows of those seasons, `data.panel.panel_of_season`; each system's
  newest stored table, `data.public_ratings.latest`; `params/bias_held_back.json`, the held-back column.
- **Writes:** `docs/data/bias.json`: the season, the players compared, the two width multipliers, the three systems
  with their weights and dates, the held-back column's first and last season and build, and one row per stat with
  offense, defense, total, the lean against the held-back games and the standard errors.
- **How:** the players are those with 60 or more offensive possessions whom all three systems list. The consensus
  is 50% xRAPM, 30% xrapm.com's 3-year RAPM and 20% DARKO, per side, the owner's of 2026-11-24, when LOKI and
  Pulse were dropped and no 2026-27 LEBRON was published. Each side of OpenRAPM is multiplied once to the
  consensus's standard deviation, the consensus subtracted, and that gap regressed on each standardized stat alone,
  weighted by offensive possessions: the slope per one standard deviation is the page's number, with a
  heteroskedasticity-robust standard error. The 15 stats are the 13 box rates and on-court and off-court plus-minus.
- **vs game results, last 10 seasons:** the incumbent build's within-season test, its held-back stints of 2017 to
  2026.  Each stint's points minus the ten players' ratings, built without its games, is fitted by weighted least
  squares on the offense five's and the defense five's summed z, the stat from the fold's own fit games in standard
  deviations of the fold's players with 60 or more offensive possessions, with team levels per fold, garbage time,
  the margin, the fives' playing time and the ratings' sums, squares and spreads free.  The defense five's
  coefficient minus the offense five's is OpenRAPM minus the games, per player and per standard deviation.  Its
  standard error is the larger of the ten seasons' spread and that of the same lean on another player's stat handed
  along his career, 200 times.  Fixed until a new build is adopted: then `scratch/2026-11-23_synergy/extract.py`,
  `scratch/2026-11-24_bias_heldback/heldback_lean.py` and `write_params.py` (notes/DECISIONS.md, "The Bias page's
  leans on held-back games").
- **The systems' tables:** `python -m openrapm data public-ratings` asks each system's public page once, checks the
  table, and stores it in `data/public_ratings/<season>/<system>/<day>.parquet`, out of git: the ratings are their
  makers'. EPM, nbarapm.com's time-decay RAPM and xPM are not pulled: their terms of use or robots file forbid it
  (`data/public_ratings.py`).
- **Guards:** `site --bias` writes nothing, with one line saying why, when a system has no stored table for the
  season, is dated before the season's first game, or runs against OpenRAPM on a side.
- **Command:** `python -m openrapm data public-ratings`, then `python -m openrapm site --bias`.
- **Code:** `src/openrapm/bias.py`, `data/public_ratings.py`, `commands/site.py`, `docs/bias.html`.

## The Detail view (`decomposition.py`)

- **On the site:** since 2026-12-29 the Ratings page's Detail button shows each group of stats' total from the
  player-season page's `docs/data/player_seasons/totals.json` (`commands/player_seasons.py`), offense and defense
  together, not this split (the owner: "take these headlines and make them the 'detail' page instead"). The Summary button beside it shows three
  numbers for offense, defense and total: his own stats; teammates and opponents; on/off plus the RAPM adjustment.
- **For:** every published rating split, offense and defense separately, into Box score + Box Adj + On adj + Off adj +
  Team SOS, which add up to the rating (the owner's design, 2026-10-13; the names of 2026-11-03).
- **Reads:** the ratings table and its step-3 table, each season's two designs, and the box scores' teams.
- **Writes:** `docs/data/decompose_openrapm.json`, one row per player-season of `ratings.json`, with the player's teams
  in the order he joined them, "SAC/IND"; and `docs/data/ratings_list.json`, the ratings alone with each player's
  teams, which the Ratings page opens on before it asks for anything larger. Its aUSG, TOvX and ScoRtg are the Misc
  page's, `docs/misc.html`.
- **How:** Box Adj is the table's `box_adj_off` and `box_adj_def`; Box score is the prior less Box Adj. The games'
  part `u` is a weighted sum of the season's row outcomes, so grouping the rows splits it: the rows he is on the court
  for, On adj; his team's rows without him, in games he played and games he missed, Off adj; every other row, Team
  SOS. Step 3 is solved again for each season and target on the table's own priors to get the weights.
- **Checks:** the run stops before writing unless the pieces add up to every rating, the refit reproduces every `u`
  and every prior scale in the table, every player has a name and a team, and the file's rows and ratings are
  `ratings.json`'s. `tests/test_decompose_openrapm_site.py` checks the committed file against `ratings.json`.
- **Command:** `python -m openrapm site --openrapm-decomposition`, about two minutes; rerun after every ratings build.
- **Code:** `src/openrapm/decomposition.py`, `commands/site.py`, `docs/index.html`.

## The morning job

`scripts/daily_update.sh` rates the season in progress, config.yaml's `last_season`, 2027, and publishes it. Task
Scheduler runs it on the project's machine at 6 AM Eastern, after the night's games are final; about 13 minutes.

```bash
python -m openrapm data ingest 2027 2027 RS,PO --refresh     # the game log again, games before today, Eastern
python -m openrapm data in-progress 2027             # the job stops here once 2027's Finals are over
python -m openrapm data stints 2027 2027 RS,PO --force
python -m openrapm data check-games 2027             # every game of the log has stints and the box score's points
python -m openrapm data events 2027 2027 --force
python -m openrapm data hustle-games 2027 2027       # not a step: a failure does not stop the morning
python -m openrapm data matchup-games 2027 2027      # not a step either: Box Adj leaves out a game without its file
python -m openrapm data dashboards 2027 2027 --force         # the season-to-date hustle the season in progress reads
python -m openrapm data panel --force                        # also rebuilds the season's roles rows and bio feed
python -m openrapm build --seasons 2027 --replace-seasons --save-models daily    # 2027 in place of yesterday's
python -m openrapm folds --models daily --base season_ratings_product_step3 --seasons 2027 --tag daily_k10 \
    --folds-per-repeat 10 --in-progress              # not a step: 2027 rated 30 more times, for its standard errors
python -m openrapm errors --seasons 2027 --folds daily_k10           # not a step either
python -m openrapm site --openrapm-decomposition --power --power-forecast --out-dir A:/code/spmm_site/docs
python -m openrapm data public-ratings               # not a step: the Bias page's three outside systems
python -m openrapm site --bias --out-dir A:/code/spmm_site/docs      # not a step either
python -m openrapm site --similarity --out-dir A:/code/spmm_site/docs    # only when a finished season's rating moved
python -m openrapm stat-credits --models daily --seasons 2027        # not a step: the player-season page, once main has it
python -m openrapm site --player-seasons --out-dir A:/code/spmm_site/docs    # not a step either
```

Then it commits the data files in `A:/code/spmm_site`, a worktree of `origin/main` that only the job writes, and pushes
them to `main` when one changed beyond the date it was built (`scripts/daily_files.py`, `scripts/daily_push.sh`). The
season in progress is rated from its own rows, the box-score prior told the share of the regular season played. The
Ratings page opens on it once its median player shown has 250 offensive possessions. Each morning's log is
`outputs/daily/<date>.log`, and `outputs/daily/last.txt` says how the last one ended; a dry run, `PUBLISH=0 bash
scripts/daily_update.sh`, writes the site's files to `outputs/daily/site_dry` and says how it ended in
`outputs/daily/last_dry.txt`.

What keeps the job safe with nobody looking:

- **A game cannot go missing.** `data check-games` stops the morning when a game of the game log has no stints or its
  play-by-play does not score what its box score says, after one more fetch and build of that game. Yesterday's
  ratings stay up.
- **Only the job writes the published tables.** Where the job has run, a command that would write the name `product`
  is refused unless `OPENRAPM_WRITE_PUBLISHED=1` is set, which the job sets and a full build after an adopted change
  is typed with (`src/openrapm/commands/published.py`).
- **One run at a time.** The job holds a lock (`scripts/daily_lock.sh`); `scripts/experiment_chain.sh` waits while it
  is held and between 5:50 and 7:30 AM.
- **A failure reaches a phone.** A morning that ends FAILED posts one line through ntfy.sh to the topic named in
  `outputs/daily/notify.conf`, a file out of git (`scripts/daily_notify.sh`), and a second task at 8 AM posts one when
  the job never ran (`scripts/daily_missed.sh`).
- **It stops when the season ends.** Once a team has won the title, `data in-progress` ends the morning after the
  ingest: the season is then rated with every other, by a full build.

## The code, file by file

The model layer, `src/openrapm/`, is handed data and returns numbers:

| module | what it holds |
|---|---|
| `design.py` | the stints turned into the rows, columns, target and weight every fit reads |
| `rapm.py` | step 1: plain RAPM, and the label |
| `box_prior.py` | step 2: the box-score prior |
| `second_prior.py`, `rating_line.py` | Box Adj: its inputs, and its weights fitted on held-back games |
| `early_columns.py` | Box Adj early in a season: the fade, the missed-games gap, the early weights |
| `prior_rapm.py` | step 3: the rating |
| `prior_shrink.py` | step 4: the shrink |
| `swap_adjust.py`, `swap_test.py` | step 5, off, and the lineup swaps it read |
| `settings.py` | every shipped setting and the experiment that set it |
| `features.py` | every input the box-score prior can read, and the shipped lists |
| `box_rates.py`, `on_court.py` | the padded box-score rates; a team's record with a player on and off |
| `scoring.py` | how ratings are scored on games they never saw |
| `wins.py` | WOSA |
| `rating_error.py` | the ratings' standard errors |
| `power_forecast.py` | the Power page's one rating |
| `bias.py`, `consensus.py` | the Bias page; the consensus check |
| `similarity.py`, `decomposition.py` | similar seasons; the Detail view |
| `stat_credit.py` | what each stat adds to a rating, for the player-season page |
| `trade_set.py`, `player_types.py` | the trade set; player types for the older checks |
| `simulate.py` | the simulated league of the tutorial and the tests |
| `usage.py`, `usage_creator.py` | aUSG, usage with four average teammates; check 170's passer-or-shooter model |

The data layer, `src/openrapm/data/`, reads and writes the disk and the network:

| module | what it holds |
|---|---|
| `data/config.py` | `config.yaml` and the paths it names |
| `data/seasons.py` | which seasons may be trained on, and which only rated |
| `data/ingest.py`, `data/box_scores.py`, `data/bio.py`, `data/careers.py` | the raw pulls, the per-game box counts, heights and weights, careers before 1997 |
| `data/stints.py`, `data/stint_parser.py`, `data/shot_curves.py`, `data/shots.py` | the stints, the shot curves, each shooter's expected points |
| `data/event_counts.py`, `data/creation_counts.py`, `data/foul_counts.py` | the counts read from the play-by-play |
| `data/dashboards.py`, `data/dashboard_rates.py`, `data/matchups.py` | the hustle, tracking and matchup pulls and the panel's inputs from them |
| `data/roles.py`, `data/panel.py` | the roles table and the season panel |
| `data/designs.py` | the design pieces on disk |
| `data/within_folds.py`, `data/second_prior_files.py` | the held-back games and Box Adj's sums on disk |
| `data/power_files.py`, `data/public_ratings.py`, `data/tables.py` | what the Power and Bias pages read; player names and the consensus file |
| `data/usage_files.py` | the stints and each player's team that usage's checks read |
| `data/turnovers.py` | TOvX, a player's turnovers less those his other offensive stats expect; no rating reads it |
| `data/scortg.py` | ScoRtg, relative TS% plus TS attempts per 100, minus 20, over 5; no rating reads it |
| `data/legacy_names.py` | the names files carried before 2026-10-11 |

The commands, `src/openrapm/commands/`, join the two:

| module | what it holds |
|---|---|
| `commands/cli.py` | the command line and every option |
| `commands/data.py` | `openrapm data` |
| `commands/build.py` | `openrapm rate`, `shrink`, `swap` and `build` |
| `commands/second_prior.py` | `openrapm second-prior` |
| `commands/early_columns.py` | `openrapm early-columns` |
| `commands/errors.py` | `openrapm errors` |
| `commands/stat_credits.py`, `commands/player_seasons.py` | `openrapm stat-credits`; the player-season page's files |
| `commands/within_season.py` | `openrapm folds` |
| `commands/wins.py` | `openrapm wins` |
| `commands/site.py` | `openrapm site` |
| `commands/year_over_year.py` | the year-over-year test, read by check 63 |
| `commands/compare.py`, `commands/glossary.py` | `openrapm compare`, `openrapm glossary` |
| `commands/parallel.py`, `commands/console.py`, `commands/published.py` | seasons over several processes; one thread and the console's encoding; the guard on the published tables' name |

## Where the numbered scripts went

Until the 2026-10 cleanup each stage was a numbered script; the notes in `notes/` still cite them. They are kept at
the tag `archive/research-2026-10`, for example `git show archive/research-2026-10:scripts/62_single_year_board.py`
(retired).

| old script | what it did | now |
|---|---|---|
| 01 `ingest` | game logs, play-by-play, box scores | `openrapm data ingest` |
| 02 `stints` | stints and their diagnostics | `openrapm data stints` |
| 49 `role_panel`, with 65, 69, 86 | the season panel | `openrapm data panel` |
| 62 `single_year_board` | steps 1-3 | `openrapm rate`; every step is `openrapm build` |
| 97 `within_season` | the held-back games | `openrapm folds` |
| 98 `calibrator` | a calibrator on the folds, not adopted, and the reader of a fold | the reader is `data/within_folds.py`; the calibrator is retired |
| 99 `prior_shrink` | step 4 | `openrapm shrink` |
| 91 `swap_adjust` | step 5 | `openrapm swap` |
| 52 `site` | `docs/data/ratings.json` | `openrapm site` |
| 76 `bias_groups` | the first Bias page, by player type | retired 2026-11-05; `openrapm site --bias` writes today's page |
| 83 `decompose_site` | the vanilla RAPM page's data | retired 2026-11-16 with the page; at the tag `archive/research-2026-11` |
| 63, 64, 66, 70, 73, 88, 90, 95, 101, 113, 135, 137, 138 | the checks | `scripts/checks/`, same number and name |
| every other number | research | retired |

Old flags and names that the notes use, and what they are now:

| in the notes | now |
|---|---|
| 62 `--exclude_neighbours=1` | `--setting test` |
| 62 `--booster_params=lgb1`, `--save_models=X` | `--booster-params lgb1`, `--save-models X` |
| 62 `--features=boruta_noonc` | `--features box_score_and_bio`, the old name still works |
| target `xpts_ft` | `points_with_expected_free_throws` |
| target `x3def_w0.25`, `x3def` | `points_with_expected_opponent_threes`, `points_with_expected_opponent_threes_all` |
| the noise control `noise_regroup2` | `--fold-assignment 1` |
| 99 `--rule=test`, `--tag=X` | `openrapm shrink --setting test --folds X` |
| 97 `--check_only` | `openrapm folds --reproduce-only` |
| `outputs/role_panel_season.parquet` | `outputs/season_panel.parquet`, every column renamed; `src/openrapm/data/legacy_names.py` maps each old name |
| the game-by-game, Kumo and elastic-net box-score priors, experiments 114-118 and 121-122 | removed 2026-11-16; at the tag `archive/research-2026-11` |

## The checks

`scripts/checks/` holds the numbered checks; each prints what it measures and reads the tables it is handed without
changing them. **Every build** marks the readings `scripts/experiment_chain.sh` takes for each candidate; **full**
the ones it adds with `FULL_READINGS=1`; **by hand** a tool that is run when needed; **one-off** a study whose result
is in `notes/DECISIONS.md` under its number, kept so it can be read again, and which may need older inputs to run.

| check | when | what it answers |
|---|---|---|
| `63_yoy.py` | every build | the year-over-year test: how well a season's ratings predict the games of the seasons either side |
| `64_consensus_report.py` | full | rank agreement and spread against the consensus of public metrics; reported, never selected on |
| `66_compare.py` | every build | which players a change moves: tables side by side for one season, as an HTML page, the 2026 top 20 |
| `70_tradeset.py` | full | the trade set: what a player's comings and goings say his rating did not already know |
| `73_tradeloss.py` | full | the trade loss: which table leaves smaller trade-set corrections, same players |
| `88_yoy_by_player.py` | full | which players a year-over-year difference comes from, by quality tier, team change and age |
| `90_swap_test.py` | full | the swap test: does a table order teammates the way their lineup swaps do |
| `95_miss_by_group.py` | by hand | where the ratings miss most, by fifths of every statistic and by player type |
| `101_log_run.py` | by hand | one experiment's row in `experiments/runs.csv` |
| `113_swap_explain.py` | by hand | one team's swap adjustment, player by player; the step is off as shipped |
| `135_robust_review.py` | by hand | every test cut into slices, counted beside a noise control and a replicate |
| `137_stat_calibration.py` | one-off | calibration curves of the miss against each input |
| `138_heldout_audit.py` | full | on held-back games, are players high on some input rated too high or too low |
| `141_stepwise_inputs.py` | one-off | forward stepwise selection of the box-score prior's inputs, on one half of the seasons |
| `142_era_screen.py` | one-off | the prior's training rows weighted toward the rated season, or its ratios against the league |
| `143_warm_start_screen.py` | one-off | the pooled prior, then a few trees on rows near the rated season |
| `144_team_season_labels.py` | one-off | team-season flags in step 1's labels, and how far they move the labels |
| `145_piece_multipliers.py` | one-off | how much of each piece of a rating holds up on held-back games |
| `146_dashboard_screen.py` | one-off | the tracking and hustle dashboards as prior inputs |
| `147_era_flag_screen.py` | one-off | an era flag as a prior input |
| `148_noise_column_screen.py` | one-off | what check 146's placebo column gained from |
| `149_matchup_screen.py` | one-off | each player's matchup assignment as a prior input |
| `150_column_subsampling_screen.py` | one-off | each tree of the prior shown only part of its inputs |
| `151_wowy.py` | every build | the within-season WOWY test, the one that decides: how a team does when its lineup changes, on held-back games |
| `152_decider_tune.py` | one-off | the prior's LightGBM settings chosen by the within-season WOWY test |
| `153_swap_audit.py` | one-off | what the swap adjustment did: a real misrating of kinds of players, or something else |
| `154_self_creation.py` | one-off | do the amount and concentration of self-creation in a lineup move its points beyond the ratings |
| `155_input_screen.py` | one-off | each candidate input against a shuffled copy of itself, on the within-season test |
| `156_shrink_refit.py` | one-off | the shrink's four fixed settings refitted for one system |
| `157_wins_model.py` | one-off | the win model against the games and the standings; the pace ridge's penalty |
| `158_high_leverage.py` | one-off | do players play differently from their rating when a possession counts most |
| `159_power_next10.py` | one-off | Power as the starting point for a team's next 10 games |
| `160_power_next10_select.py` | one-off | which last-10 stats to keep in that forecast |
| `161_power_next10_audit.py` | one-off | an audit of checks 159 and 160 |
| `162_power_next10_recent.py` | one-off | the last-10 stats with the latest 5 games counted double |
| `163_power_next10_recency.py` | one-off | the best recency weighting over a team's last 10 games |
| `164_power_next10_schedule.py` | one-off | are the last-10 stats a stand-in for an easier schedule ahead |
| `165_power_forecast_weights.py` | one-off | the Power table's multipliers and weights by point in the season |
| `166_power_forecast_refit.py` | one-off | the Power table's weights refitted on the ratings the page multiplies, a line through six points; replaced by 172 |
| `168_usage_rapm.py` | by hand | one season's rUSG table, usage with four average teammates, next to raw share |
| `169_usage_movers.py` | one-off | does a season's usage predict a player's share on his new team the next season |
| `170_usage_creator.py` | one-off | did the passer or the shooter create an assisted make; not identified from lineups |
| `171_assist_credit.py` | one-off | the passer's share of an assisted make, 0.33, from box rates against offense RAPM |
| `172_power_smooth_weights.py` | by hand | the Power table's multipliers as one smooth curve per side; `--write` after every new build |

`scripts/experiment_chain.sh` runs the build and the readings for one experiment; `README.md` and `CONTRIBUTING.md`
say how.
