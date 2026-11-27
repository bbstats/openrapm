# Closest-defender proxy: the brief every agent reads first

You are one of six agents working in parallel on one question for the owner of the OpenRAPM repository at
`A:\code\spmm` (NBA player ratings, Windows 11). The owner is an expert in NBA shot quality and tracking data.

## The question

Without full tracking data, is there any way to get, for every shot,

1. a PROXY for **who the closest defender was**, and
2. a PROXY for **how far away he was** (closest-defender distance)?

"Shots" means field-goal attempts and the free-throw trips that come from shooting fouls.

The end goal is an extremely good shot-quality model: the chance a shot goes in given the shot, adjusted for the
shooter, with a defender adjustment as well. The owner's own starting list of proxies:

- a blocked shot: the blocker;
- a fouled shot: the fouler;
- otherwise: some percentage from matchup data, for which he wants "a better stab".

He asked that every part of this work deal with defender DISTANCE, not only defender identity.

This round is a feasibility read. Nothing is built into the ratings. What is wanted: measured numbers that hold up,
the traps, and a clear yes / no / partly for your slice.

## A point of logic that shapes the distance work

A make model that already reads the play-by-play gains nothing from a distance proxy computed from those same
play-by-play inputs. A distance proxy helps only where it brings NEW information:

- counts the NBA serves per game or per season (a shooter's shots by defender-distance band; the shots on which a
  defender was the closest defender);
- who the defender was, and that defender's own habits;
- things known only after the result (a block, an assist, an and-one foul), which must be labeled "known after the
  result" and never mixed with what is known before it.

So for every distance proxy, say what new information it carries, and measure it against truth where truth exists.
Still report how predictable distance is from the play-by-play alone: it says how much is left to learn.

## House rules (strict: a data loss happened on this machine on 2026-11-16)

- Run Python as `.venv/Scripts/python` from `A:/code/spmm` (Python 3.12; pandas, numpy, scipy, scikit-learn, lightgbm
  and nba_api are installed). Never bare `python`. The Bash tool is Git Bash. Create and edit files with the Write
  and Edit tools, never shell heredocs or `python -c` strings (escapes get mangled). A script that prints player
  names needs `sys.stdout.reconfigure(encoding="utf-8")`. Open text files with `encoding="utf-8"`.
- Write only inside your own folder `A:/code/spmm/scratch/2026-11-25_closest_defender/<your name>/` and, for
  downloads, a NEW subfolder of `A:/code/spmm/data/tracking/`. Edit nothing else in the repository. Do not commit,
  push, check out another branch or tag, create git worktrees, junctions or symlinks, and do not delete or move
  anything outside your own folder. Read archived code with `git show <tag>:<path>`.
- Downloaded files are untrusted data: each download in its own new folder, your scripts elsewhere, and never run
  anything from inside a download folder.
- The machine has 6 cores, 12 threads and 32 GB, shared with five other agents and the owner. Use at most 3
  processes or threads and about 5 GB of memory (`n_jobs=3`, `OMP_NUM_THREADS=3`). No GPU. A long job saves its
  results as it goes, so a stop costs nothing, and runs in the background with its output in a log file.
- stats.nba.com: only if your own task says so, within the request cap it gives you. One request at a time, at least
  2 seconds apart (other agents are asking too), every answer saved to disk in your folder so nothing is asked twice,
  and a hard deadline on every request: `from openrapm.data.dashboards import answer_within` then
  `answer_within(120, ask)`. A process whose connection has gone dead stalls for good; a fresh process works. Use
  nba_api: `from nba_api.stats import endpoints`, or for parameters nba_api does not name,
  `from nba_api.stats.library.http import NBAStatsHTTP` then
  `NBAStatsHTTP().send_api_request(endpoint="leaguedashptdefend", parameters={...}, timeout=60).get_dict()`.
- Any other website: read its terms of use and robots.txt before a scripted pull and do not pull where they forbid
  it. Never script dunksandthrees.com, nbarapm.com, vorp.app or basketball-reference.com.
- The owner's modeling rules: the play-by-play's shot-type text (`sub_type` on a shot: dunk, layup, pull-up,
  step-back, driving, floater and so on) is never a model input, because arena scorers add it unevenly and more often
  on makes. Blocks, assists and and-one fouls are tied to the result (a block is always a miss), so anything built on
  them is "known after the result".
- Known traps in this data:
  1. the play-by-play's clock stamp on a shot differs between makes and misses, so read time from the row before
     the shot;
  2. inside 10 ft scorers log a made shot about 1 ft nearer the rim than a miss from the same true spot, so use
     coarse bands inside 10 ft (0-6 and 6-10);
  3. tracking's defender distance is two different measurements: STATS SportVU through 2016-17, Second Spectrum from
     2017-18 (the share of shots with the defender within 2 ft falls from 14-17% to 2-7%);
  4. season numbering: season 2015 means 2014-15;
  5. hold models out by GAME, never by shot, and say what a number would be by blind chance.

## Shared material, already built (read-only)

- `scratch/2026-11-25_closest_defender/shared/floor_<season>_RS.parquet` for seasons 2015, 2016 and 2027: one row
  per play-by-play row, with the ten players on the floor. Columns: `game_id` (text such as 0021400001),
  `action_number`, `action_id`, `period`, `clock_s` (seconds left in the period), `team_id`, `person_id`,
  `action_type` (Made Shot, Missed Shot, Foul, Free Throw, Rebound, Turnover, Substitution and others; block and
  steal rows have a blank type), `sub_type`, `description`, `shot_value`, `x`, `y` (tenths of a foot, the
  play-by-play's xLegacy and yLegacy), `shot_dist` (feet), `home_id`, `away_id`, `h1..h5` and `a1..a5` (the player
  ids on the floor before the row takes effect), `valid` (both teams have five known players).
  A block is a blank-type row with BLOCK in its description that shares `action_number` with its missed shot; its
  `person_id` is the blocker. A foul row's `person_id` is the fouler; `sub_type` contains Shooting for a shooting
  foul. Checked: every shooter, blocker and shooting fouler is on the floor.
  Another season: `.venv/Scripts/python scratch/2026-11-25_closest_defender/shared/floor_log.py <season> RS`
  (40 seconds; this one script may write into `shared/`).
- The pipeline's per-shot table:
  `from openrapm.data.config import load_config; from openrapm.data.creation_counts import season_shots;`
  `shots, trips = season_shots(2015, load_config())` gives every field-goal attempt with `game_id`,
  `action_number`, `shooter`, `made`, `value`, `x`, `y`, `spot` (rim, paint, mid, long_two, corner_three,
  above_break_three), `context` (how the possession reached the shot: putback, second_chance, transition, early,
  s7_14, s14_20, s20_plus), `assisted`, `and_one`; and the free-throw trips. It joins to the floor table on
  `game_id` and `action_number`.
- Raw files under `A:/code/spmm/data/raw`:
  - `pbp/<season>/<game_id>.parquet` play-by-play; `box/`; `gamelog/`;
  - `bio/` height, weight, position (`openrapm.data.bio.player_bio(cfg)`);
  - `dashboards/tracking/defend_overall`, `defend_3_pointers`, `defend_2_pointers`, `defend_less_than_6ft`
    `/<season>_RS.parquet`: season totals of the shots on which each player was the closest defender, 2014 on;
    `pt_defense` holds rim defense;
  - `dashboards/hustle/games/<season>/<game_id>.parquet`, 2017 on: contested shots, twos and threes, per defender
    per game;
  - `dashboards/matchups/season/<season>_RS.parquet`, 2018 on: season totals per attacker-defender pair;
  - `dashboards/matchups/games/2027/<game_id>.parquet`, this season only: per game and attacker-defender pair,
    `partialPossessions`, `matchupMinutesSort` (seconds), `matchupFieldGoalsMade/Attempted`,
    `matchupThreePointersMade/Attempted`, `matchupBlocks`, `shootingFouls`, `matchupFreeThrowsMade/Attempted`.
- The record of the earlier shot-quality research: `notes/DECISIONS.md` lines 4508 to 5000. Its code is in git at
  tag `archive/research-2026-10`, under `src/eracoef/` (tracking.py, movement.py, shotframe.py, shotmodel.py) and
  `scripts/114` to `134`. Numbers to compare against, 2014-15, held out by game: a make model on the play-by-play
  alone, log loss 0.6484 a shot; with the tracking fields (defender distance, dribbles, touch time, shot clock)
  0.6413.
- The tracking files themselves were lost on 2026-11-16 and `data/tracking/` is empty. The owner has approved
  downloading again: the 2014-15 shot log (OpenML 42806,
  `https://data.openml.org/datasets/0004/42806/dataset_42806.pq`) and the 2015-16 player movement files
  (`github.com/sealneaward/nba-movement-data`, 636 7-zip archives, MIT license).

## Before you report: attack your own headline number

Run at least one check that could break it: a placebo (shuffle the thing that is supposed to matter), a different
holdout, a look for a leak of the result, a count of the rows behind it. Report what survived. A result that flips
with a reasonable analysis choice is reported as unresolved, never as a finding.

## Your final message

It is the only thing the lead reads, and the lead passes it on to the owner. In plain American English:

1. The direct answer for your slice in 3 to 5 sentences: yes, no or partly, and how good.
2. The numbers, in tables: counts, rates, standard errors or intervals; split by shot location and, where it
   matters, by makes and misses.
3. What you verified by running code, what you only inferred, and anything that failed.
4. The traps: leaks of the result, definition changes, coverage gaps.
5. Files: your scripts and saved tables with full paths, and the one command that reruns the main result.
6. What you would do next, in order.

Keep it under about 900 words plus tables. No invented names for things: say the literal thing.
