"""The switch of experiment 149 (the owner, 2026-12-09, through the question tool, on the full build and the season
so far: "Adopt and publish (Recommended)"): the shipped settings, config.yaml's key for a player of few matchup
possessions, the tests that pin them and the docs name Box Adj's line with the two matchup inputs on the defense end,
its held-back games and its early-column sums.  Run with no build running, after
scratch/2026-12-08_wing_defense/product149.sh has finished.  Every replacement must find its text the number of times
it names, once unless told, or nothing is written.  A file keeps its line endings.  The chain's incumbent is switched
separately, once its noise control is built.  After scratch/2026-11-19_box_adj_reads/switch143.py.

    .venv/Scripts/python -I scratch/2026-12-08_wing_defense/switch149.py [--dry]
"""
import sys
from pathlib import Path

LINE, OLD_LINE = "wing149_line", "rd143_line"
LIST = "context_types_no_age_team_zones_defence_only_matchups_centred"
OLD_LIST = "context_types_no_age_team_zones_defence_only_centred"
FOLDS, TENTH, SO_FAR = "wing149_early,wing149_within", "wing149_k10", "wing149_so_far"
OLD_FOLDS, OLD_TENTH, OLD_SO_FAR = "rd143_early,rd143_within", "rd143_k10", "rd143_so_far"

CHANGES = {
    "config.yaml": [
        ('''body_inputs: season_listing   # height and weight: each season's own listing on the barefoot ruler, as shipped since
                              # experiment 99, or each player's median listing over his career ("career_median")
''', '''body_inputs: season_listing   # height and weight: each season's own listing on the barefoot ruler, as shipped since
                              # experiment 99, or each player's median listing over his career ("career_median")
matchup_defence_few_possessions: padded   # Box Adj's two matchup inputs for a player of few matchup possessions
                              # (data/matchups.py): each bin's average padded toward the season's before it serves as
                              # a target, and his harder cover padded toward it as his turnovers forced are, as
                              # shipped since experiment 149, adopted 2026-12-09.  "as_counted", experiment 147 as
                              # built, is the value when the key is unset: a config file without this line makes
                              # other numbers than the shipped line was fitted on
'''),
    ],
    "src/openrapm/settings.py": [
        (f'''    # {OLD_LINE} since 2026-11-19: the line without age (experiment 142) that also reads his offensive rebound share and
    # his close-game share of team possessions on the defense end (notes/DECISIONS.md, experiment 143), weights fitted
    # on the within-season test through the ridge (experiment 134), the team's shots counted by five zones (experiment
    # 139), on the held-back games of the rebuild of 2026-11-17 without Box Adj.  "" reads the box-score prior itself
    second_prior: str = "{OLD_LINE}"
''', f'''    # {LINE} since 2026-12-09: the line without age (experiment 142) that reads his offensive rebound share and
    # his close-game share of team possessions on the defense end (experiment 143) and, from the matchup box scores of
    # 2018 on, how much harder his cover is and the turnovers he forces on his own man, on the defense end too
    # (notes/DECISIONS.md, experiment 149); weights fitted on the within-season test through the ridge (experiment
    # 134), the team's shots counted by five zones (experiment 139), on the held-back games of the rebuild of
    # 2026-11-17 without Box Adj.  {OLD_LINE} before it.  "" reads the box-score prior itself
    second_prior: str = "{LINE}"
'''),
        (f'''    # 2026-11-18: no rating reads a player's age.  With his offensive rebound share and close-game share of team
    # possessions on the defense end since experiment 143, adopted 2026-11-19
    second_prior_inputs: str = "{OLD_LIST}"
''', f'''    # 2026-11-18: no rating reads a player's age.  With his offensive rebound share and close-game share of team
    # possessions on the defense end since experiment 143, adopted 2026-11-19.  With two more on the defense end from
    # the matchup box scores since experiment 149, adopted 2026-12-09 (second_prior.MATCHUP_DEFENCE): how much more
    # his own man creates than the average attacker he faced, and the turnovers his attackers committed against him
    # over what their rates expect, a player of few matchup possessions padded (config.yaml's
    # matchup_defence_few_possessions).  A season before 2018 has no matchup box scores: its line is solved without
    # the two and its ratings do not read them
    second_prior_inputs: str = "{LIST}"
'''),
        (f'''    # {OLD_SO_FAR} since experiment 146, adopted 2026-12-01 (notes/DECISIONS.md, "The two early-season fixes built
    # into the package, switched off" and the sections under it; the owner, through the question tool, on the tests
    # through the real build: "Credit only (Recommended)"); "" before it
    early_columns: str = "{OLD_SO_FAR}"
''', f'''    # On since experiment 146, adopted 2026-12-01 (notes/DECISIONS.md, "The two early-season fixes built into the
    # package, switched off" and the sections under it; the owner, through the question tool, on the tests through
    # the real build: "Credit only (Recommended)"); "" before it.  {SO_FAR} since 2026-12-09, the sums fitted
    # beside experiment 149's line on its inputs; {OLD_SO_FAR}, beside experiment 143's, until then
    early_columns: str = "{SO_FAR}"
'''),
        (f'''    # build brings its own, experiment 143's since 2026-11-19; the method is experiment 33b's
    folds_tag: str = "{OLD_FOLDS}"
''', f'''    # build brings its own, experiment 149's since 2026-12-09; the method is experiment 33b's.  Its files of the
    # seasons before 2018, which the two matchup inputs do not reach, are experiment 143's own, copied
    folds_tag: str = "{FOLDS}"
'''),
        (f'''    # 2026-10-22: "we are going to do it"); "" fits on folds_tag alone, as the experiment chain does.  Experiment
    # 143's own since 2026-11-19
    extrapolate_folds_tag: str = "{OLD_TENTH}"
''', f'''    # 2026-10-22: "we are going to do it"); "" fits on folds_tag alone, as the experiment chain does.  Experiment
    # 149's own since 2026-12-09, its files of the seasons before 2018 experiment 143's, copied
    extrapolate_folds_tag: str = "{TENTH}"
'''),
    ],
    "src/openrapm/commands/cli.py": [
        ('''                        help="what Box Adj's line reads, a key of second_prior.INPUT_SETS: "
                             "context_types_no_age_team_zones_defence_only_centred, shipped, is the box-score prior "
                             "on both ends, the eight context numbers, his box rates, role and body, his team's shots "
                             "by zone with him on and off the court, and on defense his offensive rebound share and "
                             "close-game share; context_types_no_age_team_zones_centred is the same without those "
                             "two; context_types_no_age_team_zones_defence_only_matchups_centred is the shipped list "
                             "with two more on defense from the matchup box scores, 2018 on: how much more his own "
                             "man creates than the average attacker he faced, and the turnovers his attackers "
                             "committed against him over what their rates expect.  "
''', '''                        help="what Box Adj's line reads, a key of second_prior.INPUT_SETS: "
                             "context_types_no_age_team_zones_defence_only_matchups_centred, shipped, is the "
                             "box-score prior on both ends, the eight context numbers, his box rates, role and body, "
                             "his team's shots by zone with him on and off the court, on defense his offensive "
                             "rebound share and close-game share, and on defense from the matchup box scores, 2018 "
                             "on, how much more his own man creates than the average attacker he faced and the "
                             "turnovers his attackers committed against him over what their rates expect; "
                             "context_types_no_age_team_zones_defence_only_centred is the same without the two "
                             "matchup inputs; context_types_no_age_team_zones_centred is that without the rebound "
                             "share and the close-game share.  "
'''),
        ('''                        help="the inputs, a key of second_prior.INPUT_SETS: "
                             "context_types_no_age_team_zones_defence_only_centred, shipped, is the box-score prior on "
                             "both ends, the eight context numbers, his box rates, role and body, his team's shots by "
                             "zone with him on and off the court, and on defense his offensive rebound share and "
                             "close-game share; context_types_no_age_team_zones_centred is the same without those two; "
                             "context_types_no_age_team_zones_defence_only_matchups_centred is the shipped list with "
                             "two more on defense from the matchup box scores, 2018 on: how much more his own man "
                             "creates than the average attacker he faced, and the turnovers his attackers committed "
                             "against him over what their rates expect; "
''', '''                        help="the inputs, a key of second_prior.INPUT_SETS: "
                             "context_types_no_age_team_zones_defence_only_matchups_centred, shipped, is the "
                             "box-score prior on both ends, the eight context numbers, his box rates, role and body, "
                             "his team's shots by zone with him on and off the court, on defense his offensive "
                             "rebound share and close-game share, and on defense from the matchup box scores, 2018 "
                             "on, how much more his own man creates than the average attacker he faced and the "
                             "turnovers his attackers committed against him over what their rates expect; "
                             "context_types_no_age_team_zones_defence_only_centred is the same without the two "
                             "matchup inputs; context_types_no_age_team_zones_centred is that without the rebound "
                             "share and the close-game share; "
'''),
        (f'''                             "{OLD_FOLDS}")''', f'''                             "{FOLDS}")'''),
    ],
    "src/openrapm/commands/early_columns.py": [
        (f"[--line {OLD_LINE}]", f"[--line {LINE}]"),
        (f"--tag {OLD_SO_FAR}` reads", f"--tag {SO_FAR}` reads"),
        (f"`openrapm build --early-columns {OLD_SO_FAR}`", f"`openrapm build --early-columns {SO_FAR}`"),
    ],
    "src/openrapm/commands/errors.py": [
        (f"1997-2026 from {OLD_TENTH}", f"1997-2026 from {TENTH}"),
    ],
    "src/openrapm/data/second_prior_files.py": [
        (f"outputs/early_columns/{OLD_SO_FAR}/sums_looks_cut25_held_2019.npz",
         f"outputs/early_columns/{SO_FAR}/sums_looks_cut25_held_2019.npz"),
    ],
    "src/openrapm/data/matchups.py": [
        ('''2026-12-09: "Box Adj, repaired (Recommended)").  As experiment 147 built the two ("as_counted", the value when the key
is unset), a player with a handful of matchup possessions reads noise: his cover is whoever he stood beside for those
''', '''2026-12-09: "Box Adj, repaired (Recommended)"; config.yaml says "padded" since its adoption the same day, the numbers
the shipped line was fitted on).  As experiment 147 built the two ("as_counted", the value when the key is unset), a
player with a handful of matchup possessions reads noise: his cover is whoever he stood beside for those
'''),
    ],
    "src/openrapm/second_prior.py": [
        ('''defense study's matchup read: "Test both inputs (Recommended)"): the list above plus `MATCHUP_DEFENCE`, from the
''', '''defense study's matchup read: "Test both inputs (Recommended)"; shipped since experiment 149, adopted 2026-12-09, a
player of few matchup possessions padded): the list above plus `MATCHUP_DEFENCE`, from the
'''),
    ],
    "tests/test_cli.py": [
        (f'["settings"].prior.second_prior == "{OLD_LINE}"', f'["settings"].prior.second_prior == "{LINE}"'),
        (f'    assert default == "{OLD_LIST}"', f'    assert default == "{LIST}"'),
    ],
    "tests/test_settings.py": [
        (f'    assert PRODUCT.prior.second_prior == "{OLD_LINE}"     # experiment 143, the two defense inputs',
         f'    assert PRODUCT.prior.second_prior == "{LINE}"     # experiment 149, the two matchup inputs'),
        (f'    assert PRODUCT.prior.second_prior_inputs == "{OLD_LIST}"   # exp 143',
         f'    assert PRODUCT.prior.second_prior_inputs == (            # experiment 149\n        "{LIST}")'),
        (f'    assert PRODUCT.prior.early_columns == "{OLD_SO_FAR}"     # experiment 146, adopted 2026-12-01:',
         f'    assert PRODUCT.prior.early_columns == "{SO_FAR}"   # experiment 146, adopted 2026-12-01:'),
        (f'    assert PRODUCT.shrink.folds_tag == "{OLD_FOLDS}"         # experiment 143\'s',
         f'    assert PRODUCT.shrink.folds_tag == "{FOLDS}"     # experiment 149\'s'),
        (f'    assert PRODUCT.shrink.extrapolate_folds_tag == "{OLD_TENTH}"             # experiments 101 and 143',
         f'    assert PRODUCT.shrink.extrapolate_folds_tag == "{TENTH}"           # experiments 101 and 149'),
        ('''def test_a_factor_by_era_holds_from_its_first_season_until_the_next():
''', '''def test_the_config_pads_a_player_of_few_matchup_possessions():
    """Box Adj's shipped line was fitted on the two matchup inputs padded (experiment 149, adopted 2026-12-09), and
    the key unset makes experiment 147's numbers (data/matchups.py): config.yaml has to say so."""
    from openrapm import second_prior
    from openrapm.data.matchups import FEW_POSSESSIONS
    assert second_prior.reads_matchup_defence(PRODUCT.prior.second_prior_inputs)
    assert load_config()["matchup_defence_few_possessions"] == "padded" == FEW_POSSESSIONS[1]


def test_a_factor_by_era_holds_from_its_first_season_until_the_next():
'''),
    ],
    "tests/test_early_columns.py": [
        (f'    assert PRODUCT.prior.early_columns == "{OLD_SO_FAR}" == TEST.prior.early_columns',
         f'    assert PRODUCT.prior.early_columns == "{SO_FAR}" == TEST.prior.early_columns'),
    ],
    "tests/test_matchup_defence.py": [
        ('    assert PRODUCT.prior.second_prior_inputs == SHIPPED, "off by default: the shipped line reads neither"',
         '    assert PRODUCT.prior.second_prior_inputs == MATCHUPS, "shipped since experiment 149, adopted 2026-12-09"'),
        ("def test_the_list_is_the_shipped_one_and_the_two():", "def test_the_list_is_the_one_before_and_the_two():"),
        ("# every other input as shipped", "# every other input as without the two"),
        ("SHIPPED", "WITHOUT", 6),        # the list without the two: experiment 143's, shipped until 2026-12-09
    ],
    "PIPELINE.md": [
        ("| `openrapm data matchup-games FIRST LAST` | `data/raw/dashboards/matchups/games/` | no shipped input; "
         "experiment 120 tried them |",
         "| `openrapm data matchup-games FIRST LAST` | `data/raw/dashboards/matchups/games/` | Box Adj's two matchup "
         "inputs on defense, from 2018 (experiment 149); a finished season from 2018 on stops without its files |"),
        ("- **How:** one straight line per side over 58 inputs, every one from the rated season:",
         "- **How:** one straight line per side over 60 inputs, 58 in a season before 2018, every one from the rated "
         "season:"),
        ('''    50 such team possessions (experiment 143); both read 0 on offense, a column the line weighs 0.
''', '''    50 such team possessions (experiment 143); both read 0 on offense, a column the line weighs 0;
  - on defense alone, from the league's per-game matchup box scores, which say who guarded whom, 2018 on (experiment
    149, adopted 2026-12-09; `data/matchups.py`): how much more his own man creates than the average attacker of the
    fives he defended against, in self-created shots per 100, and the turnovers his attackers committed against him
    over what their rates against everyone else expect, per 100 matchup possessions. Both are padded toward the
    average of players with about as many matchup possessions, that average itself padded toward the season's
    (config.yaml's `matchup_defence_few_possessions`, `padded`), and both read 0 on offense. A season before 2018 has
    no matchup box scores: its line is solved without the two (`second_prior.missing_columns`), so its ratings do not
    read them.
'''),
        (f'''- **Settings:** `PriorSettings.second_prior`, the sums `{OLD_LINE}`; `second_prior_inputs`,
  `{OLD_LIST}` (experiments 134, 139, 142 and 143); `second_prior_team_totals`, `held`
''', f'''- **Settings:** `PriorSettings.second_prior`, the sums `{LINE}`; `second_prior_inputs`,
  `{LIST}` (experiments 134, 139, 142, 143 and 149);
  `second_prior_team_totals`, `held`
'''),
        (f'''- **The shipped sums:** since 2026-11-19, `openrapm second-prior --models rebuilt_base --folds
  rebuilt_base_early,rebuilt_base_within --tag {OLD_LINE} --target rating --inputs
  {OLD_LIST}`, on the held-back games of the rebuild of 2026-11-17 without Box Adj
  (`scratch/2026-11-19_box_adj_reads/build143.sh`).  Over the line before it, `noage142_line`, they add four columns,
  the two inputs on each end, and agree with it on the others to 3e-15.
''', f'''- **The shipped sums:** since 2026-12-09, `openrapm second-prior --models rebuilt_base --folds
  rebuilt_base_early,rebuilt_base_within --tag {LINE} --target rating --inputs
  {LIST}`, on the held-back games of the rebuild of 2026-11-17
  without Box Adj, a player of few matchup possessions padded (`scratch/2026-12-08_wing_defense/build149.sh`).  Over
  the line before it, `{OLD_LINE}`, they add four columns, the two inputs on each end, 0 before 2018, and agree with
  it on the others to 1.2e-16.
'''),
        (f"sums are `PriorSettings.early_columns` `{OLD_SO_FAR}`.", f"sums are `PriorSettings.early_columns` `{SO_FAR}`."),
        (f'''  - the held-back games `{OLD_FOLDS}`, experiment 143's, seasons 1997-2026 pinned
    (`folds_tag`, `fold_seasons`): every adopted build brings its own.
''', f'''  - the held-back games `{FOLDS}`, experiment 149's, seasons 1997-2026 pinned
    (`folds_tag`, `fold_seasons`): every adopted build brings its own. Experiment 149's files of the seasons before
    2018, which its two inputs do not reach, are experiment 143's, copied.
'''),
        (f"fitted again on sets holding back a tenth of the games, `{OLD_TENTH}`, and",
         f"fitted again on sets holding back a tenth of the games, `{TENTH}`, and"),
        (f"`outputs/within/{OLD_TENTH}/`, and each season's published", f"`outputs/within/{TENTH}/`, and each season's published"),
        (f"# 1997-2026 from {OLD_TENTH}, 22 seconds", f"# 1997-2026 from {TENTH}, 22 seconds"),
        ("python -m openrapm data matchup-games 2027 2027      # not a step either",
         "python -m openrapm data matchup-games 2027 2027      # not a step either: Box Adj leaves out a game without "
         "its file"),
    ],
    "GLOSSARY.md": [
        ("opponents': 56 inputs an end and two more on defense, his offensive rebound share and his close-game share "
         "of team possessions, every one from the rated season and none of them his age (`second_prior.py`).",
         "opponents': 56 inputs an end and four more on defense, his offensive rebound share, his close-game share of "
         "team possessions and, from the matchup box scores of 2018 on, how much more his own man creates than the "
         "average attacker he faced and the turnovers his attackers committed against him over what their rates "
         "expect; every one from the rated season and none of them his age (`second_prior.py`)."),
    ],
    "scripts/daily_update.sh": [
        ('''#      season's roles rows and bio feed); the new games' per-game hustle box scores and matchups are asked for
#      between, not as steps, since nothing the morning publishes reads them
''', '''#      season's roles rows and bio feed); the new games' per-game hustle box scores and matchups are asked for
#      between, not as steps: nothing the morning publishes reads the hustle files, and Box Adj's two matchup inputs
#      (experiment 149) leave out a game whose matchup file the league has not posted yet
'''),
        ('''# reads its hustle from the league's season-to-date dashboards (data/panel.py) and no model reads the matchups yet, so
# a game the league has not processed by morning must not stop the publish.  Both are asked again tomorrow.
''', '''# reads its hustle from the league's season-to-date dashboards (data/panel.py), and Box Adj's two matchup inputs
# (experiment 149, adopted 2026-12-09) are made from the games whose matchup file is on disk
# (data/matchups.matchup_pairs), so a game the league has not processed by morning must not stop the publish: its
# matchups count from the morning its file arrives.  Both are asked again tomorrow.
'''),
    ],
}


def main() -> None:
    dry = "--dry" in sys.argv
    texts = {}
    for path, changes in CHANGES.items():
        raw = Path(path).read_bytes()
        crlf = b"\r\n" in raw
        text = raw.decode("utf-8").replace("\r\n", "\n")
        for old, new, *times in changes:
            times = times[0] if times else 1
            if text.count(old) != times:
                raise SystemExit(f"{path}: found {text.count(old)} times, not {times}, nothing written:\n{old}")
            text = text.replace(old, new)
        long = [line for line in text.split("\n") if len(line) > 120 and not path.endswith(".md")]
        if long and path.endswith((".py", ".sh", ".yaml")):
            before = {line for line in raw.decode("utf-8").replace("\r\n", "\n").split("\n") if len(line) > 120}
            fresh = [line for line in long if line not in before]
            if fresh:
                raise SystemExit(f"{path}: a new line is longer than 120 characters, nothing written:\n{fresh[0]}")
        texts[path] = (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")
    if dry:
        print(f"every replacement found in {len(texts)} files; nothing written")
        return
    for path, data in texts.items():
        Path(path).write_bytes(data)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
