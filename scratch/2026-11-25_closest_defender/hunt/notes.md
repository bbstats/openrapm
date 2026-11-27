# hunt: what already exists outside the repository (2026-11-26)

Web search, page reading, the GitHub API (through the logged-in `gh`), HTTP range reads of the first and last bytes of
large files (headers and a few rows, never a whole data set), the Wayback Machine's index, and three local
tabulations of dashboards already on disk. No stats.nba.com request was made (its robots.txt was not read either: the
permission check refused it). The sources table is `sources.csv`.

## 1. Per-shot data with the closest defender

**Found: the full 2013-14 and the full 2014-15 shot logs, every shooter, on GitHub (hwchase17/sportvu).**
The notebook `SportVu_1.ipynb` pulls `playerdashptshotlog` for every player in `commonallplayers` with FROM_YEAR <=
season <= TO_YEAR, plus each player's shot chart, and prints the shapes:
- 2014-15: shot log 203,590 rows; shot chart 205,550 (the league's 205,570 attempts); joined 200,532.
- 2013-14: shot log 202,689 rows (Nylon Calculus counted 202,690 raw logs); shot chart 204,126; joined 200,963.
The 2014-15 file runs to April (first rows: game 0021401153, APR 05, 2015), so it holds the ~75,000 shots that the
Kaggle/OpenML copy (to 2015-03-04, ~281 shooters, 128,069 rows) lacks. Committed 2015-09-29 and 2015-10-02. No license
file. The join is the author's own per-player positional merge with the shot chart (GAME_ID twice, PERIOD twice); the
owner's own join by shot order (127,522 of 128,069 in 2014-15, notes/DECISIONS.md line 4560) is the better one to reuse.
A second 2013-14 copy: cwang912/nba_sportvu_data `nbasportsvu201314.csv` (31 MB, the same columns), committed 2014-11.
A second full 2014-15 copy: tdy/NBAstat `shot.csv` (26 MB; `getData.R` loops over 490 player ids; rows from APR 13-15
2015), last pushed 2015-12-05. geoffpoon/nba_shot_chart holds byte-identical copies of the hwchase17 files.
The scan (`github_shotlog_scan.py`, 197 repositories, 927 files over 5 MB, 68 with defender columns) found no other
season: the rest are the Kaggle file (16,423,917 bytes) or edits of it.

**Not found: any 2015-16 shot log.** The Wayback index shows the endpoint alive (answering 400 to a bare URL) through
2015-12-29 and 404 from 2016-01-29 on: the logs were withdrawn in January 2016. Archive.org has 7 good captures, all
2014-15, of 2 players. GitHub code search on the shot log's column names over ~200 repositories (github_scan) found no
2015-16 table; Kaggle, Hugging Face, data.world, Zenodo, figshare searches found none.

**No derived per-shot table from the 2015-16 movement files** (closest defender and distance at release) is
committed anywhere I looked: plasma6767/Closeout, dimitrisnikolaou10 (empty placeholder CSVs), a-argy/SwishNet,
juanma6610/reading-floor-sloan, ismayc/tracking-study (spacing hull at the shot for 10 games, no defenders) carry
code or plans only. The Hugging Face copy (dcayton) is the same 600+ games repackaged. No other season of public
movement data exists.

**From 2016-17 on, nothing public per shot.** The only per-shot defender table seen is the commercial Cleaning the
Glass Pro feed (Hawk-Eye era: five defender rows a shot, distance from the shooter and the rim at the shot frame,
velocity 0.6 s before and after). NBA.com's Shot Difficulty page (2025-26, 2026-27) is per player. NBA.com's
robots.txt disallows `/stats/events/` (the video event pages) and `/api/*` for every agent.

## 2. Definitions

- SportVU distances are "measured body-to-body, as are all SportVU distances between players" (Seth Partnow, Nylon
  Calculus, 2015-10-01). Closest defender distance is "the distance of the closest defender to the shooter when the
  shot is released" (Daly-Grafstein and Bornn, 2019; their data 2014-15 STATS).
- NBA.com glossary: "Contested Shot: Any shot where the closest defender is within 3.5 feet". Hustle "Contested
  Shots: the number of times a defensive player or team closes out and raises a hand to contest a shot prior to its
  release". Hustle stats were logged by trained people watching video in Secaucus (2016 playoffs on; SI 2017).
- Matchups (Second Spectrum, 2017-18 on): "assigned based on an algorithm that estimates which player the defender
  was guarding for the majority of a defensive possession"; a defender screened off at the last second "would still
  receive credit as the defender" (Ian Levy, Nylon Calculus, 2018-03-05). Glossary: HELP BLK, "blocks a defensive
  player recorded on a different defensive player than the one they were matched up with".
- Hawk-Eye (Sony) replaced Second Spectrum as the league's optical tracking from 2023-24 (NBA press release, Sports
  Video Group 2023-03-09). The NBA's xFG% (2025-10-01 article): 29 body points at 60 Hz, features from one second
  before the shot to release, defense read as the closest defender's NEAREST HAND to the ball, hand height, hip
  distance, a pressure score and "vision interference"; no shot clock, no identities.

### Measured here from the dashboards on disk (`defend_dashboard_coverage.py`, `matchup_help_shares.py`)

The "closest defender" dashboards (`leaguedashptdefend`, saved as `defend_*`) are not one measurement:

| seasons | defended attempts / league attempts | twos | threes | under 6 ft share of defended |
|---|---|---|---|---|
| 2013-14 to 2016-17 (STATS) | 0.996-0.998 | 0.996-0.998 | 0.996-0.998 | 0.321-0.327 |
| 2017-18 to 2023-24 | 1.081-1.118 | 1.125-1.206 | 0.971-1.005 | 0.371-0.389 |
| 2024-25 to 2026-27 | 0.960-0.993 | 0.959-0.994 | 0.960-0.991 | 0.318-0.335 |

In 2017-18 to 2023-24 the summed defended attempts equal the matchup data's MATCHUP_FGA to within a handful
(228,948 against 228,953 in 2017-18; 239,011 against 239,009 in 2018-19): in those seasons the "closest defender"
dashboard is the matchup data's charge, and a two near the rim is charged to more than one defender. In the same
seasons the matchup defender has 67-70% of the league's blocks (so about 30-33% are help blocks); from 2024-25 he has
97-99%. The break is at 2024-25, not 2019-20: nothing changes in these totals between 2018-19 and 2019-20.

Hustle contested shots per league attempt fall steadily: 0.74 (2016-17), 0.73, 0.71, 0.68, 0.60, 0.57, 0.52, 0.47,
0.45 (2024-25), 0.46: a logging standard that drifts by season, not a fixed definition.

## 3. Prior work

- Nathan Walker, "Reinterpreting Defenders with SportVU", Nylon Calculus 2015-03-06: "On 31% of all blocked shots,
  the closest defender is listed as a different player than the blocker" (2014-15 shot logs); misattributed shots
  have a median closest-defender distance of 2 ft and shot distance 4.9 ft.
- Franks, Miller, Bornn, Goldsberry (AoAS 2015, arXiv 1405.0231): hidden Markov model of who guards whom, each
  defender's mean position 0.62 offender + 0.11 ball + 0.27 hoop; 2013-14 STATS; ~115,000 shot possessions; the
  shot's defender is the matched defender at the moment of the shot, with distance capped; no accuracy number and no
  closest-defender agreement number.
- Keshri, Oh, Zhang, Iyengar (JQAS 2019): bond-breaking HMM; the 2017 NESSIS slides (seen in search results only,
  the PDF failed to open) give defensive-assignment accuracy 0.7597 for a closest-defender baseline, 0.9179 for the
  fixed-weights model of Franks et al., 0.9541 for theirs.
- Daly-Grafstein and Bornn: RB-FG% (JQAS 2019) and shot trajectories (JSA 2020): 50,916 2014-15 threes; tight shots
  have 56% more variance in depth and 38% more in left-right; trajectory classifies 79.6% against 61% for defender
  distance plus location.
- Chang, Maheswaran et al., Sloan 2014 "Quantifying Shot Quality in the NBA" (paper not opened; ESPN 2016 article
  by Maheswaran: inputs are positions, distances and velocities of the shooter, the closest defender, the next
  closest defender and the ball).
- Bocskocsky, Ezekowitz, Stein (Sloan 2014): SportVU shot difficulty with defender distance; hot hand 1.2-2.4 pp.
- Krishna Narsu: Shot Difficulty (APBRmetrics 2015-05), then KOBE, "Krishna's Objective Basket Estimator" (Nylon
  Calculus 2015-09-28): two regressions (close, long) on the shot logs with defender distance capped at 10 ft and
  shooter-minus-defender height; accuracy 0.636 / 0.610 out of sample; no log loss.
- No public work estimating the closest defender or his distance WITHOUT tracking was found.

## 4. Shot-quality models

- Blackport (pbpstats) open notebook: play-by-play only, XGBoost plus CatBoost per zone, test 2016-17 log loss
  0.6478 (rim 0.6197, other twos 0.6739, threes 0.6503). No defender input.
- Synergy (Sportradar) Shot Quality: logistic regression; distance, defensive pressure, play type, shot clock,
  possession start; "for catch-and-shoot jumpers, our loggers note whether the shot was guarded or unguarded"; no
  accuracy number.
- BBall Index: three-point shot quality from "openness", self-creation, location and movement; no number.
- Cleaning the Glass public site: no shot-quality model found; its Pro feed is the per-shot defender table above.
- NBA xFG% (Hawk-Eye): see definitions; no accuracy published.
- Only public held-out numbers on what the defender is worth: the owner's own 0.6484 to 0.6413 (2014-15).
