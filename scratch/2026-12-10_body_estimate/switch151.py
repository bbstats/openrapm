"""The switch of experiment 151 (the owner, 2026-12-11, through the question tool, on the season so far: "Adopt and
publish both (Recommended)"): the shipped settings name the box-score prior without height and weight, Box Adj's
line on the estimate's list, its held-back games and its early-column sums; config.yaml fills the estimate in the
panel; Similarity reads neither listing; the tests that pin them and the docs follow.  Run with no build running,
after scratch/2026-12-10_body_estimate/product151.sh has finished.  Every replacement must find its text the number
of times it names, once unless told, or nothing is written.  A file keeps its line endings.  The chain's incumbent is
switched separately, once its noise control is built.  After scratch/2026-12-08_wing_defense/switch149.py.

    .venv/Scripts/python -I scratch/2026-12-10_body_estimate/switch151.py [--dry]

After it: `openrapm glossary`, `python examples/tutorial.py --small --write-golden`, every test, the lint check.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SET, OLD_SET = "hustle_no_three_pct_self_creation_no_body", "hustle_no_three_pct_self_creation"
LINE, OLD_LINE = "est151a_line", "wing149_line"
LIST = "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred"
OLD_LIST = "context_types_no_age_team_zones_defence_only_matchups_centred"
FOLDS, TENTH, SO_FAR = "est151a_early,est151a_within", "est151a_k10", "est151a_so_far"
OLD_FOLDS, OLD_TENTH, OLD_SO_FAR = "wing149_early,wing149_within", "wing149_k10", "wing149_so_far"

BOX_ADJ_HELP_OLD = '''                             "context_types_no_age_team_zones_defence_only_matchups_centred, shipped, is the "
                             "box-score prior on both ends, the eight context numbers, his box rates, role and body, "
                             "his team's shots by zone with him on and off the court, on defense his offensive "
                             "rebound share and close-game share, and on defense from the matchup box scores, 2018 "
                             "on, how much more his own man creates than the average attacker he faced and the "
                             "turnovers his attackers committed against him over what their rates expect; "
                             "context_types_no_age_no_body_team_zones_defence_only_matchups_centred is the shipped "
                             "list without height and weight; "
                             "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred is that "
                             "with height and weight estimated from his play-by-play counts, which needs a panel "
                             "built with panel_body_estimate; "
                             "context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred "
                             "is that with the two shuffled among the season's players; "
                             "context_types_no_age_team_zones_defence_only_centred is the same without the two "
                             "matchup inputs; context_types_no_age_team_zones_centred is that without the rebound "
'''
BOX_ADJ_HELP_NEW = '''                             "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred, "
                             "shipped, is the box-score prior on both ends, the eight context numbers, his box rates "
                             "and role, his height and weight estimated from his play-by-play counts (a panel built "
                             "with panel_body_estimate), his team's shots by zone with him on and off the court, on "
                             "defense his offensive rebound share and close-game share, and on defense from the "
                             "matchup box scores, 2018 on, how much more his own man creates than the average "
                             "attacker he faced and the turnovers his attackers committed against him over what "
                             "their rates expect; "
                             "context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred "
                             "is that with the two estimates shuffled among the season's players; "
                             "context_types_no_age_no_body_team_zones_defence_only_matchups_centred is that without "
                             "them; context_types_no_age_team_zones_defence_only_matchups_centred is that with his "
                             "listed height and weight in their place, shipped until 2026-12-11; "
                             "context_types_no_age_team_zones_defence_only_centred is that without the two "
                             "matchup inputs; context_types_no_age_team_zones_centred is that without the rebound "
'''

CHANGES = {
    "config.yaml": [
        ('''body_inputs: season_listing   # height and weight: each season's own listing on the barefoot ruler, as shipped since
                              # experiment 99, or each player's median listing over his career ("career_median")
''', '''body_inputs: season_listing   # height and weight: each season's own listing on the barefoot ruler, as shipped since
                              # experiment 99, or each player's median listing over his career ("career_median").  No
                              # rating reads a listing since experiment 150: only the estimate's lines below are
                              # fitted to them
panel_body_estimate: true     # the season panel's height and weight estimated from the play-by-play counts
                              # (data/panel.py, features.BODY_ESTIMATE), which Box Adj reads in place of the listings
                              # since experiment 151, adopted 2026-12-11; `openrapm data panel` fits the lines on the
                              # finished seasons and writes them beside the panel.  false or unset leaves the four
                              # columns empty
'''),
    ],
    "src/openrapm/settings.py": [
        (f'''    # the season's box score, role and body, the hustle box score's counts summed over the games a rating is built from
    # (missing before 2017), three-point % off the offense, and on offense the owner's self-creation
    # (notes/DECISIONS.md, experiment 110, adopted 2026-10-25, on experiments 45, 59, 76 and 77 before it);
    # features.FEATURE_SETS says
    # what each list holds
    feature_set: str = "{OLD_SET}"
''', f'''    # the season's box score and role, the hustle box score's counts summed over the games a rating is built from
    # (missing before 2017), three-point % off the offense, and on offense the owner's self-creation
    # (notes/DECISIONS.md, experiment 110, adopted 2026-10-25, on experiments 45, 59, 76 and 77 before it); without
    # height and weight since experiment 150, adopted 2026-12-11 with experiment 151 (the owner, 2026-12-10: "only
    # 'stuff on the court' as inputs"), "{OLD_SET}" before it; features.FEATURE_SETS says
    # what each list holds
    feature_set: str = "{SET}"
'''),
        (f'''    # {OLD_LINE} since 2026-12-09: the line without age (experiment 142) that reads his offensive rebound share and
    # his close-game share of team possessions on the defense end (experiment 143) and, from the matchup box scores of
    # 2018 on, how much harder his cover is and the turnovers he forces on his own man, on the defense end too
    # (notes/DECISIONS.md, experiment 149); weights fitted on the within-season test through the ridge (experiment
    # 134), the team's shots counted by five zones (experiment 139), on the held-back games of the rebuild of
    # 2026-11-17 without Box Adj.  rd143_line before it.  "" reads the box-score prior itself
    second_prior: str = "{OLD_LINE}"
''', f'''    # {LINE} since 2026-12-11: the line without age (experiment 142) that reads his offensive rebound share and
    # his close-game share of team possessions on the defense end (experiment 143), from the matchup box scores of
    # 2018 on how much harder his cover is and the turnovers he forces on his own man, on the defense end too
    # (experiment 149), and in place of his listed height and weight the two estimated from his play-by-play counts
    # (notes/DECISIONS.md, experiments 150 and 151); weights fitted on the within-season test through the ridge
    # (experiment 134), the team's shots counted by five zones (experiment 139), on the held-back games of experiment
    # 150's base, the box-score prior without height and weight and without Box Adj.  {OLD_LINE} before it.  ""
    # reads the box-score prior itself
    second_prior: str = "{LINE}"
'''),
        (f'''    # matchup_defence_few_possessions).  A season before 2018 has no matchup box scores: its line is solved without
    # the two and its ratings do not read them
    second_prior_inputs: str = "{OLD_LIST}"
''', f'''    # matchup_defence_few_possessions).  A season before 2018 has no matchup box scores: its line is solved without
    # the two and its ratings do not read them.  Since experiment 151, adopted 2026-12-11: no listed height or weight,
    # and in their place the two estimated from his play-by-play counts (features.BODY_ESTIMATE; the panel built
    # under config.yaml's panel_body_estimate)
    second_prior_inputs: str = "{LIST}"
'''),
        (f'''    # the real build: "Credit only (Recommended)"); "" before it.  {OLD_SO_FAR} since 2026-12-09, the sums fitted
    # beside experiment 149's line on its inputs; rd143_so_far, beside experiment 143's, until then
    early_columns: str = "{OLD_SO_FAR}"
''', f'''    # the real build: "Credit only (Recommended)"); "" before it.  {SO_FAR} since 2026-12-11, the sums fitted
    # beside experiment 151's line on its inputs; {OLD_SO_FAR}, beside experiment 149's, until then
    early_columns: str = "{SO_FAR}"
'''),
        (f'''    # build brings its own, experiment 149's since 2026-12-09; the method is experiment 33b's.  Its files of the
    # seasons before 2018, which the two matchup inputs do not reach, are experiment 143's own, copied
    folds_tag: str = "{OLD_FOLDS}"
''', f'''    # build brings its own, experiment 151's since 2026-12-11; the method is experiment 33b's
    folds_tag: str = "{FOLDS}"
'''),
        (f'''    # 2026-10-22: "we are going to do it"); "" fits on folds_tag alone, as the experiment chain does.  Experiment
    # 149's own since 2026-12-09, its files of the seasons before 2018 experiment 143's, copied
    extrapolate_folds_tag: str = "{OLD_TENTH}"
''', f'''    # 2026-10-22: "we are going to do it"); "" fits on folds_tag alone, as the experiment chain does.  Experiment
    # 151's own since 2026-12-11, every season built
    extrapolate_folds_tag: str = "{TENTH}"
'''),
    ],
    "src/openrapm/features.py": [
        ('''    # experiment 150 (the owner, 2026-12-10: "only 'stuff on the court' as inputs"): the shipped lists without height
    # and weight, every other input in its order; 17 on offense and 16 on defense
''', '''    # experiment 150 (the owner, 2026-12-10: "only 'stuff on the court' as inputs"): experiment 110's lists without
    # height and weight, every other input in its order; 17 on offense and 16 on defense; shipped since 2026-12-11
'''),
        ('''    "no_career_counts": _NO_CAREER,
''', '''    "no_career_counts": _NO_CAREER,
    # Similarity's inputs since 2026-12-11 (the owner, 2026-12-10, on height and weight: "Yes, out of Similarity too
    # (Recommended)"): the same without the two
    "no_career_counts_no_body": {side: [name for name in _NO_CAREER[side] if name not in LISTED_BODY]
                                 for side in ("O", "D")},
'''),
    ],
    "src/openrapm/commands/site.py": [
        ('''# and so cannot place a 1998 season beside a 2020 one; the lists are unchanged by that adoption
SIMILARITY_FEATURE_SET = "no_career_counts"
''', '''# and so cannot place a 1998 season beside a 2020 one; the lists are unchanged by that adoption.  Without height and
# weight since 2026-12-11 (the owner, 2026-12-10: "Yes, out of Similarity too (Recommended)")
SIMILARITY_FEATURE_SET = "no_career_counts_no_body"
'''),
    ],
    "src/openrapm/commands/cli.py": [
        (BOX_ADJ_HELP_OLD, BOX_ADJ_HELP_NEW, 2),
        (f'''                             "{OLD_FOLDS}")''', f'''                             "{FOLDS}")'''),
    ],
    "src/openrapm/commands/early_columns.py": [
        (f"[--line {OLD_LINE}]", f"[--line {LINE}]"),
        (f'''Example: `openrapm early-columns --folds looks_cut10_held,looks_cut25_held,looks_cut50_held --tag {OLD_SO_FAR}` reads
each season of 1997-2026 rated from its first tenth, quarter and half; `openrapm build --early-columns {OLD_SO_FAR}`
then rates a season in progress with the early columns on.
''', f'''Example: `openrapm early-columns --folds est151a_cut10_held,est151a_cut25_held,est151a_cut50_held --tag {SO_FAR}`
reads each season of 1997-2026 rated from its first tenth, quarter and half; `openrapm build --early-columns
{SO_FAR}` then rates a season in progress with the early columns on.
'''),
    ],
    "src/openrapm/commands/errors.py": [
        (f"1997-2026 from {OLD_TENTH}", f"1997-2026 from {TENTH}"),
    ],
    "src/openrapm/data/second_prior_files.py": [
        (f"outputs/early_columns/{OLD_SO_FAR}/sums_looks_cut25_held_2019.npz",
         f"outputs/early_columns/{SO_FAR}/sums_est151a_cut25_held_2019.npz"),
    ],
    "src/openrapm/second_prior.py": [
        ('''# step 5's numbers are (`type_names`); 60 an end, 58 before 2018.  Needs a panel built with `panel_body_estimate`
''', '''# step 5's numbers are (`type_names`); 60 an end, 58 before 2018.  Needs a panel built with `panel_body_estimate`.
# Shipped since 2026-12-11 (the owner: "Adopt and publish both (Recommended)")
'''),
    ],
    "scripts/experiment_chain.sh": [
        (f"BASE_FLAGS=${{BASE_FLAGS:---booster-params lgb1_tune2 --features {OLD_SET}}}",
         f"BASE_FLAGS=${{BASE_FLAGS:---booster-params lgb1_tune2 --features {SET}}}"),
    ],
    "examples/tutorial.py": [
        ('''# and the inputs before the hustle counts (the simulated league has no hustle box score)
SETTINGS = replace(PRODUCT, targets=Targets(offence="pts", defence="pts"),
                   prior=replace(PRODUCT.prior, feature_set="no_career_counts"))
''', '''# and the inputs before the hustle counts (the simulated league has no hustle box score), without height and weight,
# which no rating reads
SETTINGS = replace(PRODUCT, targets=Targets(offence="pts", defence="pts"),
                   prior=replace(PRODUCT.prior, feature_set="no_career_counts_no_body"))
'''),
    ],
    "tests/test_settings.py": [
        (f'''    assert PRODUCT.prior.feature_set == "{OLD_SET}"     # experiment 110, adopted 2026-10-25''',
         f'''    assert PRODUCT.prior.feature_set == "{SET}"     # experiments 110 and 150'''),
        (f'''    assert PRODUCT.prior.second_prior == "{OLD_LINE}"     # experiment 149, the two matchup inputs''',
         f'''    assert PRODUCT.prior.second_prior == "{LINE}"     # experiment 151, the estimate in Box Adj'''),
        (f'''    assert PRODUCT.prior.second_prior_inputs == (            # experiment 149
        "{OLD_LIST}")''', f'''    assert PRODUCT.prior.second_prior_inputs == (            # experiment 151
        "{LIST}")'''),
        (f'''    assert PRODUCT.prior.early_columns == "{OLD_SO_FAR}"   # experiment 146, adopted 2026-12-01:''',
         f'''    assert PRODUCT.prior.early_columns == "{SO_FAR}"   # experiment 146, adopted 2026-12-01:'''),
        (f'''    assert PRODUCT.shrink.folds_tag == "{OLD_FOLDS}"     # experiment 149's''',
         f'''    assert PRODUCT.shrink.folds_tag == "{FOLDS}"     # experiment 151's'''),
        (f'''    assert PRODUCT.shrink.extrapolate_folds_tag == "{OLD_TENTH}"           # experiments 101 and 149''',
         f'''    assert PRODUCT.shrink.extrapolate_folds_tag == "{TENTH}"           # experiments 101 and 151'''),
        ('''    assert load_config()["matchup_defence_few_possessions"] == "padded" == FEW_POSSESSIONS[1]
''', '''    assert load_config()["matchup_defence_few_possessions"] == "padded" == FEW_POSSESSIONS[1]


def test_the_config_fills_the_estimate_box_adj_reads():
    """Box Adj's shipped list reads height and weight estimated from the counts (experiment 151, adopted 2026-12-11),
    which a panel holds only under panel_body_estimate: config.yaml has to say so."""
    from openrapm import features, second_prior
    assert set(features.BODY_ESTIMATE) <= set(second_prior.INPUT_SETS[PRODUCT.prior.second_prior_inputs])
    assert load_config()["panel_body_estimate"] is True
'''),
    ],
    "tests/test_cli.py": [
        (f'''["settings"].prior.second_prior == "{OLD_LINE}"''', f'''["settings"].prior.second_prior == "{LINE}"'''),
        (f'''    assert default == "{OLD_LIST}"''', f'''    assert default == "{LIST}"'''),
    ],
    "tests/test_early_columns.py": [
        (f'''    assert PRODUCT.prior.early_columns == "{OLD_SO_FAR}" == TEST.prior.early_columns''',
         f'''    assert PRODUCT.prior.early_columns == "{SO_FAR}" == TEST.prior.early_columns'''),
    ],
    "tests/test_body_estimate.py": [
        ('''(Recommended)").  The lists are off by default, and a panel holds the columns only under `panel_body_estimate`."""''',
         '''(Recommended)"), and in Box Adj adopted 2026-12-11: "Adopt and publish both (Recommended)".  A panel holds the
columns only under `panel_body_estimate`, which config.yaml turns on."""'''),
        ('''    assert PRODUCT.prior.feature_set == "hustle_no_three_pct_self_creation"     # off until the owner adopts it''',
         '''    assert PRODUCT.prior.feature_set == NO_BODY_SET      # the prior reads neither the listings nor the estimate'''),
        ('''    assert PRODUCT.prior.second_prior_inputs != ESTIMATE_LIST''',
         '''    assert PRODUCT.prior.second_prior_inputs == ESTIMATE_LIST       # shipped since 2026-12-11'''),
    ],
    "tests/test_no_body.py": [
        ('''different that I accept").  Both lists are off by default until the owner adopts them."""''',
         '''different that I accept").  Shipped since 2026-12-11, with experiment 151's estimate in Box Adj; SHIPPED_SET and
SHIPPED_LIST name the lists shipped until then."""'''),
        ('''def test_the_shipped_settings_still_read_them_until_the_owner_adopts_the_change():
    assert PRODUCT.prior.feature_set == SHIPPED_SET
    assert PRODUCT.prior.second_prior_inputs == SHIPPED_LIST
''', '''def test_the_shipped_settings_read_neither_listing_since_the_owner_adopted_the_change():
    assert PRODUCT.prior.feature_set == NO_BODY_SET
    shipped = sp.INPUT_SETS[PRODUCT.prior.second_prior_inputs]
    assert not set(BODY) & set(shipped) and shipped[:58] == sp.INPUT_SETS[NO_BODY_LIST]
'''),
    ],
    "tests/test_features.py": [
        ('''        "no_career_counts": {"O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT],
                             "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT]},
''', '''        "no_career_counts": {"O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT],
                             "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT]},
        "no_career_counts_no_body": {
            "O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT and name not in ("height_in", "weight_lb")],
            "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT and name not in ("height_in", "weight_lb")]},
'''),
        ('''    stale: 18 a side as of 2026-11-16, plus the two row inputs on both."""''',
         '''    stale: 17 on offense and 16 on defense as of 2026-12-11, plus the two row inputs on both."""'''),
    ],
    "PIPELINE.md": [
        (f'''  - the inputs, `{OLD_SET}`, 18 on offense and 18 on defense, `features.FEATURE_SETS`: the
    season's box score, role and body, the hustle rates, and on offense self-creation (experiment 110). No career
    counts (experiment 59) and no on-court plus-minus (experiment 45), so the prior reads only the rated season;
    three-point % is off the offense (experiment 77).
''', f'''  - the inputs, `{SET}`, 17 on offense and 16 on defense,
    `features.FEATURE_SETS`: the season's box score and role, the hustle rates, and on offense self-creation
    (experiment 110). No career counts (experiment 59) and no on-court plus-minus (experiment 45), so the prior reads
    only the rated season; three-point % is off the offense (experiment 77); no height or weight, only what happens on
    the court (experiment 150, adopted 2026-12-11).
'''),
        ('''  - his 13 box rates, share of team possessions, share of games started, garbage-time share, height, weight; not his
    age, which no rating reads (experiment 142);
''', '''  - his 13 box rates, share of team possessions, share of games started, garbage-time share, and his height and
    weight estimated from his play-by-play counts (below); not his listed height and weight or his age, which no
    rating reads (experiments 150 and 142);
'''),
        ('''    no matchup box scores: its line is solved without the two (`second_prior.missing_columns`), so its ratings do not
    read them.
''', '''    no matchup box scores: its line is solved without the two (`second_prior.missing_columns`), so its ratings do not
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
'''),
        (f'''- **Settings:** `PriorSettings.second_prior`, the sums `{OLD_LINE}`; `second_prior_inputs`,
  `{OLD_LIST}` (experiments 134, 139, 142, 143 and 149);
''', f'''- **Settings:** `PriorSettings.second_prior`, the sums `{LINE}`; `second_prior_inputs`,
  `{LIST}` (experiments 134, 139, 142, 143,
  149, 150 and 151);
'''),
        (f'''- **The shipped sums:** since 2026-12-09, `openrapm second-prior --models rebuilt_base --folds
  rebuilt_base_early,rebuilt_base_within --tag {OLD_LINE} --target rating --inputs
  {OLD_LIST}`, on the held-back games of the rebuild of 2026-11-17
  without Box Adj, a player of few matchup possessions padded (`scratch/2026-12-08_wing_defense/build149.sh`).  Over
  the line before it, `rd143_line`, they add four columns, the two inputs on each end, 0 before 2018, and agree with
  it on the others to 1.2e-16.
''', f'''- **The shipped sums:** since 2026-12-11, `openrapm second-prior --models oncourt150_base --folds
  est151a_base_early,est151a_base_within --tag {LINE} --target rating --inputs
  {LIST}`, on the held-back games of experiment 150's
  base, the box-score prior without height and weight and without Box Adj, its folds' player files carrying the
  estimate (`scratch/2026-12-10_body_estimate/build151.sh`).
'''),
        (f"sums are `PriorSettings.early_columns` `{OLD_SO_FAR}`.", f"sums are `PriorSettings.early_columns` `{SO_FAR}`."),
        (f'''  - the held-back games `{OLD_FOLDS}`, experiment 149's, seasons 1997-2026 pinned
    (`folds_tag`, `fold_seasons`): every adopted build brings its own. Experiment 149's files of the seasons before
    2018, which its two inputs do not reach, are experiment 143's, copied.
''', f'''  - the held-back games `{FOLDS}`, experiment 151's, seasons 1997-2026 pinned
    (`folds_tag`, `fold_seasons`): every adopted build brings its own.
'''),
        (f"fitted again on sets holding back a tenth of the games, `{OLD_TENTH}`, and",
         f"fitted again on sets holding back a tenth of the games, `{TENTH}`, and"),
        (f"`outputs/within/{OLD_TENTH}/`", f"`outputs/within/{TENTH}/`"),
        (f"# 1997-2026 from {OLD_TENTH}, 22 seconds", f"# 1997-2026 from {TENTH}, 22 seconds"),
        ('''  and the season panel's inputs of the `no_career_counts` set, both sides.
''', '''  and the season panel's inputs of the `no_career_counts_no_body` set, both sides: no height or weight since
  2026-12-11 (the owner, 2026-12-10: "Yes, out of Similarity too (Recommended)").
'''),
        ("over. Each of the 31 inputs is standardized on the pool,", "over. Each of the 29 inputs is standardized on the pool,"),
    ],
    "GLOSSARY.md": [
        ("his teammates' and opponents' box-score priors with him on and off the court, his box rates, role and body, and his\n",
         "his teammates' and opponents' box-score priors with him on and off the court, his box rates and role, his height and weight estimated from his play-by-play counts, and his\n"),
        ("every one from the rated season and none of them his age (`second_prior.py`).",
         "every one from the rated season and none of them his age or his listed height and weight (`second_prior.py`)."),
    ],
    "notes/WITHIN_SEASON_LEDGER.md": [
        ('''| height, weight | the box-score prior, Box Adj | the biography table | not game data | -- |
| age | Box Adj | the roles table, from the birth date | not game data | -- |
''', '''| height, weight as listed | no rating since experiment 150, adopted 2026-12-11; only what the estimate's lines are fitted to | the biography table | not game data | -- |
| height and weight estimated from the counts | Box Adj, since experiment 151, adopted 2026-12-11 | the fit games' play-by-play counts, through lines fitted on finished seasons' listings, never the rated season or the ones beside it, nor the player's own group | **yes**: the counts from the fit games, the lines from other seasons | `tests/test_body_estimate.py`; `scratch/2026-12-10_body_estimate/cutcheck151.py` |
| age | no rating since experiment 142, adopted 2026-11-18 | the roles table, from the birth date | not game data | -- |
'''),
    ],
    "notes/HANDOFF.md": [
        (f"inputs `{OLD_SET}`, 18 a side;", f"inputs `{SET}`, 17 on offense and 16 on defense;"),
        (f"line `{OLD_LINE}` on `{OLD_LIST}`,", f"line `{LINE}` on `{LIST}`,"),
        (f"folds `{OLD_FOLDS}`, read to a full season with `{OLD_TENTH}`;",
         f"folds `{FOLDS}`, read to a full season with `{TENTH}`;"),
    ],
}

SIMILARITY_TEST = '''

def test_the_similarity_pool_reads_neither_listing():
    """The owner, 2026-12-10, on height and weight: "Yes, out of Similarity too (Recommended)"; adopted 2026-12-11."""
    from openrapm.commands.site import SIMILARITY_FEATURE_SET
    from openrapm.features import FEATURE_SETS, LISTED_BODY
    lists = FEATURE_SETS[SIMILARITY_FEATURE_SET]
    assert SIMILARITY_FEATURE_SET == "no_career_counts_no_body"
    assert not set(LISTED_BODY) & set(lists["O"] + lists["D"])
    assert lists == {side: [name for name in FEATURE_SETS["no_career_counts"][side] if name not in LISTED_BODY]
                     for side in ("O", "D")}
'''


def main() -> int:
    dry = "--dry" in sys.argv[1:]
    planned, problems = [], []
    for name, edits in CHANGES.items():
        path = ROOT / name
        raw = path.read_bytes().decode("utf-8")
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        for edit in edits:
            old, new = edit[0], edit[1]
            count = edit[2] if len(edit) > 2 else 1
            found = text.count(old)
            if found != count:
                problems.append(f"{name}: found {found} times, wanted {count}: {old[:90]!r}")
                continue
            text = text.replace(old, new)
        planned.append((path, text.replace("\n", "\r\n") if crlf else text))
    similarity = ROOT / "tests" / "test_similarity.py"
    raw = similarity.read_bytes().decode("utf-8")
    if "test_the_similarity_pool_reads_neither_listing" in raw:
        problems.append("tests/test_similarity.py already holds the new test")
    else:
        end = "\r\n" if "\r\n" in raw else "\n"
        planned.append((similarity, raw.rstrip("\r\n") + end + SIMILARITY_TEST.replace("\n", end)))
    for line in problems:
        print("NOT FOUND", line)
    if problems:
        print("nothing written")
        return 1
    for path, text in planned:
        print(f"{'would write' if dry else 'wrote'} {path.relative_to(ROOT)}")
        if not dry:
            path.write_bytes(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
