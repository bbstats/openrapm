"""Between steps 2 and 3: the second prior, a player's box-score prior corrected for who he played with and against.

Step 2's booster reads a player's own box score.  A box score also depends on the other nine players on the court:
beside good shooters a passer's assists come easier, and against bench units a bench player's points come easier.
This module fits by how much, on games the box scores were not counted in, and step 3 pulls the season's RAPM toward
the corrected number instead of the box-score prior (the owner, 2026-10-19: "take the handoff idea ... in as inputs to
the prior, to hopefully learn a correction factor"; notes/DECISIONS.md, experiment 81).

Words used below
    stint row         one stint seen from one side (swap_test.season_rows): the offence's five, the defence's five,
                      both teams, the game and the possessions.  A stint gives two rows, one per end
    box-score prior   step 2's answer for one player, raw sign: on offense points scored per 100, on defense points
                      allowed per 100
    on the court      the stint rows he played, on either end
    on the bench      the stint rows of the games he played in where his team was on the court without him
    never saw him     every number in a player's inputs comes from boosters that never trained on his rows: in each
                      bag, the fold booster that left him out, or the bag's full booster when no fold did
                      (box_prior.predict's rule).  A teammate's prior inside his inputs is that same booster's answer
                      for the teammate, not the teammate's own prior, so his own other seasons cannot reach him
                      through a teammate's booster
    swap              two lineups of one team in one season that share four players (swap_test.py)
    line              the second prior: one weight on his box-score prior and one on each of his eight context
                      numbers, per side

His eight context numbers, each a possession-weighted average of box-score priors:

    teammates_offence_on       his 4 teammates' offensive priors, over his rows on the court
    teammates_defence_on       their defensive priors, over the same rows
    opponents_offence_on       the 5 opponents' offensive priors, over the same rows
    opponents_defence_on       their defensive priors
    teammates_offence_bench    his team's 5 players' offensive priors, over his rows on the bench
    teammates_defence_bench    their defensive priors
    opponents_offence_bench    the 5 opponents' offensive priors, over his rows on the bench
    opponents_defence_bench    their defensive priors

All eight keep their level: a player on a strong team carries his team's strength in them (the owner, 2026-10-19: "i
dont think you actually want to cancel out team strength here, that's a helpful data point").

Example, before padding: one game, player 7's team.  For 10 possessions he plays beside teammates whose offensive
priors are +1.0, 0.0, 0.0 and -1.0; for 5 more his team's five without him average +0.4.  His teammates_offence_on is
(1 + 0 + 0 - 1) / 4 = 0.0 and his teammates_offence_bench is +0.4.

Each number is then padded toward his team's level (the owner, 2026-10-19: "let's use padded stats yea?"), the method of
moments of on_court.py:

    padded = (n x number + k x level) / (n + k)
    tau^2  = Var_n(number - level) - sigma^2 E_n[1 / n]        k = sigma^2 / tau^2

    n        the possessions behind the number: his possessions on the court, or on the bench
    level    his team's season average of the same kind of number: the average prior of the five it put on the court,
             or of the five it faced, over all its stint rows; a player of two teams takes each by his possessions
             with it
    sigma^2  the noise of one possession, with each stint row counted as one draw because its possessions share one
             five: sum over players and their rows of w^2 (row value - his number)^2, over sum of his w
    tau^2    the spread of the numbers between players beyond that noise, one per number and season

so a bench number resting on a few possessions is mostly his team's level, and a player who never sat gets the level
itself.  The padding is the same when the line is fitted (on a fold's fit games) and when it is applied (on the rated
season), so the line's weights are read on inputs of the kind they were fitted on.  sigma^2 and tau^2 are read off the
average of all the boosters' answers; each player's number and level off the boosters that never saw him.

The line, one per side, is fitted on the swaps in the held-back games of the within-season folds
(commands/second_prior.py writes their normal equations):

    minimize over beta   sum over swaps  h (d - (x_a - x_b)' beta)^2  +  lambda |beta|^2

    x_a, x_b   the two swapped players' inputs, all from the fold's fit games: his box-score prior on this side, then
               his eight context numbers (`INPUTS`)
    d          the two lineups' points difference per 100 in the held-back games, the opponents they faced and the game
               context taken out with the fold's step-4 ratings held fixed:
                   d = r + (rating_a - rating_b)
               r is the swap's residual against those ratings (swap_adjust.residual_pairs).  The four kept players
               cancel in r, so adding back the two swapped players' own ratings leaves the observed difference minus
               the opponents' and the context's part of it
    h          the swap's information, P_a P_b / (P_a + P_b), P each lineup's possessions
    lambda     `penalty` x the mean diagonal of the Gram matrix, as step 5's type model

    second prior = x' beta, from the line fitted without the swaps of his player fold (player_id % n_folds)

A swap compares two players of one team, so the line's weights are learned inside teams; the intercept cancels in every
swap and is 0 (step 3 centers each season and refits its own scale on the second prior).  Applied to the raw levels
above, a weight learned inside teams would also move whole teams, which no swap tested.  So by default each team's total
stays the line's box-score part's, b x box-score prior, b the line's own weight on it (`TEAM_TOTALS` "held"), every
player of a team moved by the same amount:

    deviation    = line - b x box-score prior: the context part, per player
    c            = deviation - M s,   s = (W M)^-1 W deviation        every team's possession-weighted total of c is 0
    second prior = b x box-score prior + c

    W[t, i]   player i's possessions for team t on this end
    M[i, t]   the share of player i's possessions on this end that were for team t

so for a player of one team, c = deviation - his team's possession-weighted mean deviation, and the line's gaps inside
the team are kept exactly; a player of two teams moves by his mix of their two amounts.  The anchor is b x box-score
prior and not the box-score prior itself, so team totals and the gaps inside teams are on one scale and step 3's one
prior scale fits both: held at the box-score prior's own scale, about a third of the line's, step 3's scale came out
near 1.3 and stretched every team's gaps by as much (notes/DECISIONS.md, experiment 81, the first run).

Team strength still splits the credit inside a team, through the raw numbers; the team's total is the box-score
prior's.  On the held-back team-games of 48 folds of 2002, 2012, 2019 and 2025 (notes/DECISIONS.md, experiment 81), the
second prior with team totals free was worse than the incumbent in 44 of 48, and its split inside teams with the
incumbent's totals better in 44 of 48.  "free" applies the line as it is.

"spread_held" also holds the spread inside teams, as step 5 held it (notes/DECISIONS.md, "The swap adjustment with the
spread held: it passes", and experiment 90): after the team totals, one factor per season and side pulls every player
toward his main team's possession-weighted mean until the spread inside teams equals the box-score part's,
b x box-score prior's, so the line orders the players inside each team and adds no width (`hold_spread`).  Without
it, experiment 82's ratings came out wider than the incumbent's, defense 14-22% by era, as step 5's did without its
hold on 2026-10-01: 12% on offense, 27% on defense.

With step 5's inputs (`INPUT_SETS` "context_and_types", experiment 82; the owner, 2026-10-19: "wouldnt it stand to
reason to put the swap adjustments into the priors before RAPMizing? instead of doing it after RAPM?"), the line also
reads the other end's box-score prior and step 5's 19 box-score, role and body numbers (swap_adjust.PANEL_FEATURES),
each standardized with one mean and standard deviation over every player-season of the panel (`type_scale`), all from
the same games as the rest of his inputs.  Fitted on the same held-back swaps, it learns before the ridge what step 5
learns after it, and step 3 weighs it against the season's games.

The three-input prior (`INPUT_SETS` "own_teammates_opponents", experiment 92; the owner, 2026-10-21: "[stats] ->
prelim prior; [prelim prior, teammate prelim (same side of off/def), opponent prelim (other side of off/def)] -> final
prior") reads three numbers per side and nothing else:

    box_prior                  his box-score prior on this side
    teammates_same_side_on     his 4 teammates' priors on this side, summed, over his rows on the court
    opponents_other_side_on    the 5 opponents' priors on the other side, summed, over the same rows

the sums four and five times experiment 81's padded averages.  All three passed the second stage's Boruta over every
season on both sides (notes/DECISIONS.md, "Boruta on the second stage").  Its inputs are applied centered on the
season's possession-weighted average (`centred`): the line is fitted on swaps, which see only differences between
players, so it has no intercept, and each player fold's line then carried its own level, w_f x the average inputs;
in experiment 82 a player's defensive prior moved by up to 0.8 per 100 with the fold his id falls in.  Centered, every
fold's line reads 0 at the average player.  "context_and_types_centred" is experiment 82's inputs, centered so
(experiment 93); its line is 82's own (the grams of ctx82), since centering leaves the swaps' differences as they were.

The team rates (`INPUT_SETS` "context_types_team_rates_centred", experiment 128; the owner, 2026-11-03: "I wonder if we
should roll up lots more 'team share' metrics in here (like team ORB100, team TOV 100) as well", then "All eight, makes
included") add sixteen numbers per side to experiment 93's inputs, all per 100 possessions, `TEAM_RATES`:

    team_<count>_on    on offense his team's <count> over his rows on the court; on defense the <count> of the teams
                       facing his, over the same kind of rows
    team_<count>_off   the same over his rows on the bench

for made and missed threes, twos and free throws, offensive rebounds and turnovers (swap_test.TEAM_COUNTS).  They are
counted on one end only, the end the side is rated on, and padded by `pad_toward_level` toward his team's season rate of
the count, from the same rows.  That season rate is not an input itself: two players of a swap share it, so it cancels
in the swap, and the line could learn nothing from it.

Example before padding: for 10 possessions on offense with him on the court his team takes 3 offensive rebounds, and
for 5 without him 1.  His team_off_rebounds_on is 3 / 10 x 100 = 30.0, his team_off_rebounds_off 1 / 5 x 100 = 20.0, and
the level both are padded toward 4 / 15 x 100 = 26.7.

Team makes with him on are his on-court points split by shot type, and step 3 reads those points in the same games: all
eight rates read +46% of what the line's other inputs add on defense, then lost in every era of the full build
(notes/DECISIONS.md, experiment 128).  Two ways to take the direct +/- out (the owner, 2026-11-03: "eliminate the +/-
direct type stuff"; experiments 129-131):

    the inputs   `INPUT_SETS` "context_types_team_profile_centred" reads `TEAM_PROFILE_RATES`: the threes, twos and free
                 throws his team takes, made or not (`TEAM_TAKEN`), its offensive rebounds and turnovers, him on and off
    the target   `LINE_TARGETS` "prior_part": the swap's residual on the fold's whole rating with only the two players'
                 prior parts added back, d = r + (prior_a - prior_b), so what the fold's games' part already holds is
                 out of what the line may claim.  "whole_rating", the equation above, adds their whole ratings back

Example: a swap's residual is +1.0, the two players' whole ratings differ by +3.0 and their prior parts by +2.5.  The
line's target reads +4.0 on "whole_rating" and +3.5 on "prior_part": the +0.5 the fold's games' part gave the first
player is not there for an input of the fit games' lineup results to take credit for again.

`LINE_TARGETS` "rating" fits the weights on the within-season test itself, through the ridge, in place of the swaps
(rating_line.py; the owner, 2026-11-03: "there has to be a direct way to measure which features we can add"; experiments
132-134): one set of normal equations a season for both ends, solved together on the seasons the line may train on.
Every use of the line below is the same: `season_coefficients` answers with the same array.

Without age (`INPUT_SETS` "context_types_no_age_team_zones_centred", experiment 142; the owner, 2026-11-18: "I want age
removed!"): the shipped list less age, 56 inputs an end.  Age was read here and nowhere else in a rating.  Each input is
its own column of the normal equations, so this list's sums are the shipped line's with age's two columns dropped.

Two inputs on the defense end alone (`INPUT_SETS` "context_types_no_age_team_zones_defence_only_centred", experiment
143; the owner, 2026-11-19, on the reads: "Two inputs first"): the list above plus `DEFENCE_ONLY`, his offensive rebound
share and his close-game share of his team's possessions over his share of all of them (`close_game_shares`).  The read
that chose them scored each on one end; on the offense end both read 0 for every player, a column with no spread, which
the line gives weight 0 (rating_line._solve), so only the defense end weighs them.

Example: a defender on the court for 30% of his team's possessions in the last five minutes of the fourth quarter or
overtime with the margin within 5, and for 20% of all its possessions in the games he played, over 150 such team
possessions, reads (0.30 - 0.20) x 150 / (150 + 50) = +0.075.

Two matchup inputs on the defense end alone (`INPUT_SETS`
"context_types_no_age_team_zones_defence_only_matchups_centred", experiment 147; the owner, 2026-12-08, on the wing
defense study's matchup read: "Test both inputs (Recommended)"; shipped since experiment 149, adopted 2026-12-09, a
player of few matchup possessions padded): the list above plus `MATCHUP_DEFENCE`, from the
league's per-game matchup box scores of the games the rating reads (data/matchups.matchup_defence_inputs, which the
commands hand in): how much more his own man creates than the average attacker of the fives he defended against
(`GUARDED_OVER_FACED`, the second half of it `faced_self_creation`), and the turnovers his attackers committed against
him over what their rates against everyone else expect (`TURNOVERS_FORCED`).  As the two above, both read 0 on the
offense end and a defender without a value stands at the mean; the matchup box scores start in 2018, so a season
before reads 0 for everyone and only the seasons from 2018 on fit their weights.  A rated season that does not have
them is solved without them (`missing_columns`; the owner, 2026-12-08: "Both inputs, pre-2018 untouched"), so a
season before 2018 keeps the line of the list above: fitted with them in, it took the weights the other inputs get
beside the two without having the two.

Example: a defender whose attackers average 11.0 self-created shots per 100 while the fives he defended against
average 8.5 reads +2.5 on the first.

The products of two inputs (`INPUT_SETS`
"context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred", experiment 152): the shipped
list and, after it, every product of two of its inputs, each input's square among them (`PRODUCT_NAMES`), 1,830 more an
end.  A line gives each input one weight whoever the player is; a product lets one input count more, or less, beside
another.  Each input is first put at mean 0 and standard deviation 1 over the players being rated and held inside
+-`PRODUCT_CAP` (`with_products`), and the products are solved with the line under a heavier penalty of their own,
`PRODUCT_PENALTY` (rating_line.HeavyColumns).

Example: a player 1.0 standard deviations up in assists and 2.0 up in turnovers reads 2.0 on their product, and one 1.0
down in both reads 1.0.

Early in a season (early_columns.py; settings.PriorSettings.early_columns, the missed-games gap alone since
2026-12-01): a season in progress short of three quarters reads the line with early weights laid on it, fitted
beside the line on season-so-far folds (`season_early_weights`), and one more input after the line's own, the
missed-games gap (`season_second_priors`' `missed_games_gap`).  A finished season never does.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import box_prior, early_columns, rating_line, swap_adjust
from .box_rates import shrink
from .features import BODY_ESTIMATE, BODY_ESTIMATE_PLACEBO, LISTED_BODY, add_features
from .on_court import NO_SPREAD_K
from .settings import SECOND_PRIOR_TARGETS, TEAM_TOTALS
from .swap_test import DEF, OFF, TEAM_COUNTS, ZONE_COUNTS, Season

__all__ = ["CONTEXT", "BOX", "INPUTS", "OTHER_BOX", "TYPES", "INPUT_SETS", "type_scale", "standardised_types",
           "SIDE_KEYS", "BoosterAnswers", "booster_answers", "own_priors", "KINDS", "pad_toward_level",
           "context_numbers", "line_inputs", "side_inputs", "swap_targets", "held_back_grams", "season_coefficients",
           "second_priors", "TEAM_TOTALS", "team_possessions", "hold_team_totals", "hold_spread",
           "season_second_priors", "SAME_TEAMMATES", "OTHER_OPPONENTS", "CENTRED_SETS", "three_inputs", "centred",
           "reads_types", "adjustments", "TEAM_RATES", "TEAM_TAKEN", "TEAM_PROFILE_RATES", "ALL_TEAM_RATES",
           "reads_team_rates", "team_rate_numbers", "with_team_rates", "LINE_TARGETS", "box_score_positions",
           "season_first_stage", "season_weight", "DEFENCE_ONLY", "CLOSE_GAME_SHARE", "reads_defence_only",
           "close_game_shares", "defence_only_numbers", "season_early_weights", "MATCHUP_DEFENCE",
           "GUARDED_OVER_FACED", "TURNOVERS_FORCED", "reads_matchup_defence", "faced_self_creation",
           "missing_columns", "PRODUCT_NAMES", "reads_products", "with_products", "heavy_columns"]

CONTEXT = ["teammates_offence_on", "teammates_defence_on", "opponents_offence_on", "opponents_defence_on",
           "teammates_offence_bench", "teammates_defence_bench", "opponents_offence_bench", "opponents_defence_bench"]
BOX = "box_prior"
INPUTS = [BOX, *CONTEXT]              # the line's inputs, in the order of its weights
OTHER_BOX = "box_prior_other_end"     # his box-score prior on the other end, raw sign
TYPES = list(swap_adjust.PANEL_FEATURES)    # step 5's box counts, role and body, standardized (`type_scale`)
SAME_TEAMMATES = "teammates_same_side_on"     # the three-input prior's teammates, this side, summed (module docstring)
OTHER_OPPONENTS = "opponents_other_side_on"   # its opponents, the other side, summed
# his team's rates with him on the court and off it (module docstring, experiment 128)
TEAM_RATES = [f"team_{count}_{where}" for where in ("on", "off") for count in TEAM_COUNTS]
# the same without the makes (module docstring, experiment 129): the shots taken, each made plus missed
TEAM_TAKEN = ["threes_taken", "twos_taken", "free_throws_taken"]
TEAM_PROFILE_RATES = [f"team_{count}_{where}" for where in ("on", "off")
                      for count in (*TEAM_TAKEN, "off_rebounds", "turnovers")]
ALL_TEAM_RATES = [f"team_{count}_{where}" for where in ("on", "off") for count in (*TEAM_COUNTS, *TEAM_TAKEN)]
# the team's shots by zone with him on and off the court (experiment 139), and the same with the players shuffled
# within the games read, a placebo for the screen: they sit only beside rates whose stints carry the zones
ZONE_RATES = [f"team_{count}_{where}" for where in ("on", "off") for count in ZONE_COUNTS]
SHUFFLED_ZONE_RATES = [f"shuffled_{name}" for name in ZONE_RATES]
SHUFFLE_DRAW = 139
# experiment 139's build: the team rates with the shots counted by zone in place of threes and twos
TEAM_ZONE_RATES = [f"team_{count}_{where}" for where in ("on", "off")
                   for count in (*ZONE_COUNTS, "free_throws_made", "free_throws_missed", "off_rebounds", "turnovers")]
# the inputs each version of the line reads (settings.PriorSettings.second_prior_inputs)
INPUT_SETS = {"context": INPUTS, "context_and_types": [*INPUTS, OTHER_BOX, *TYPES],
              "context_and_types_centred": [*INPUTS, OTHER_BOX, *TYPES],
              "own_teammates_opponents": [BOX, SAME_TEAMMATES, OTHER_OPPONENTS],
              "context_types_team_rates_centred": [*INPUTS, OTHER_BOX, *TYPES, *TEAM_RATES],
              "context_types_team_profile_centred": [*INPUTS, OTHER_BOX, *TYPES, *TEAM_PROFILE_RATES],
              "context_types_team_rates_zones_centred": [*INPUTS, OTHER_BOX, *TYPES, *TEAM_RATES, *ZONE_RATES,
                                                         *SHUFFLED_ZONE_RATES],
              "context_types_team_zones_centred": [*INPUTS, OTHER_BOX, *TYPES, *TEAM_ZONE_RATES],
              # experiment 142: the list above less age (the owner, 2026-11-18: "I want age removed!")
              "context_types_no_age_team_zones_centred": [*INPUTS, OTHER_BOX,
                                                          *(name for name in TYPES if name != "age"),
                                                          *TEAM_ZONE_RATES]}
# experiment 143: two inputs read on the defense end alone (module docstring)
CLOSE_GAME_SHARE = "close_game_share_over_share"
DEFENCE_ONLY = ["off_rebound_share", CLOSE_GAME_SHARE]
CLOSE_GAME_PAD = 50.0             # team possessions in close games, of the padding toward no difference
INPUT_SETS["context_types_no_age_team_zones_defence_only_centred"] = [
    *INPUT_SETS["context_types_no_age_team_zones_centred"], *DEFENCE_ONLY]
# experiment 147: two matchup inputs read on the defense end alone (module docstring)
GUARDED_OVER_FACED = "attackers_guarded_self_creation_over_faced_per100"
TURNOVERS_FORCED = "matchup_turnovers_forced_per100"
MATCHUP_DEFENCE = [GUARDED_OVER_FACED, TURNOVERS_FORCED]
INPUT_SETS["context_types_no_age_team_zones_defence_only_matchups_centred"] = [
    *INPUT_SETS["context_types_no_age_team_zones_defence_only_centred"], *MATCHUP_DEFENCE]
# experiment 150 (the owner, 2026-12-10: "we need to remove height and weight please. only 'stuff on the court' as
# inputs"): the list above less height and weight, every other input in its order; 58 an end, 56 before 2018
INPUT_SETS["context_types_no_age_no_body_team_zones_defence_only_matchups_centred"] = [
    name for name in INPUT_SETS["context_types_no_age_team_zones_defence_only_matchups_centred"]
    if name not in LISTED_BODY]
# experiment 151 (the owner, 2026-12-10: "Hold for the estimate (Recommended)"): the list above with height and weight
# estimated from his play-by-play counts appended (features.BODY_ESTIMATE), read on both ends and standardized as
# step 5's numbers are (`type_names`); 60 an end, 58 before 2018.  Needs a panel built with `panel_body_estimate`.
# Shipped 2026-12-11 (the owner: "Adopt and publish both (Recommended)") to 2026-12-25
INPUT_SETS["context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred"] = [
    *INPUT_SETS["context_types_no_age_no_body_team_zones_defence_only_matchups_centred"], *BODY_ESTIMATE]
# and its control: the two shuffled among the season's players (features.BODY_ESTIMATE_PLACEBO)
INPUT_SETS["context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred"] = [
    *INPUT_SETS["context_types_no_age_no_body_team_zones_defence_only_matchups_centred"], *BODY_ESTIMATE_PLACEBO]
# experiment 152, shipped since 2026-12-25: the list above and every product of two of its inputs, squares among
# them (module docstring)
PRODUCT_BASE = "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred"
PRODUCT_PAIRS = [(a, b) for a in range(len(INPUT_SETS[PRODUCT_BASE])) for b in range(a, len(INPUT_SETS[PRODUCT_BASE]))]
PRODUCT_NAMES = [f"{INPUT_SETS[PRODUCT_BASE][a]} x {INPUT_SETS[PRODUCT_BASE][b]}" for a, b in PRODUCT_PAIRS]
PRODUCT_CAP = 3.0                 # standard deviations an input is held inside before it is multiplied
PRODUCT_PENALTY = 3.2             # rating_line.HeavyColumns.penalty
INPUT_SETS["context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred"] = [
    *INPUT_SETS[PRODUCT_BASE], *PRODUCT_NAMES]
# applied on inputs centered on the season's average (`centred`)
CENTRED_SETS = {"own_teammates_opponents", "context_and_types_centred", "context_types_team_rates_centred",
                "context_types_team_profile_centred", "context_types_team_rates_zones_centred",
                "context_types_team_zones_centred", "context_types_no_age_team_zones_centred",
                "context_types_no_age_team_zones_defence_only_centred",
                "context_types_no_age_team_zones_defence_only_matchups_centred",
                "context_types_no_age_no_body_team_zones_defence_only_matchups_centred",
                "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred",
                "context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred",
                "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred"}
SIDE_KEYS = {"offense": "O", "defense": "D"}      # swap_adjust's side names -> the priors' side keys
LINE_TARGETS = SECOND_PRIOR_TARGETS               # what the line's target adds back to a swap (module docstring)


def reads_types(input_set: str | None) -> bool:
    """Whether the line on `input_set` reads any of step 5's numbers (`TYPES`), so its inputs need their
    standardization (`type_scale`).  None, the name a file written before the setting existed carries, reads no fixed
    set.  A list that leaves one of them out, as experiment 142's leaves out age, still reads the rest.

    Example: "context_and_types" and "context_types_no_age_team_zones_centred" do, "context" and
    "own_teammates_opponents" do not.
    """
    return input_set is not None and bool(set(TYPES) & set(INPUT_SETS[input_set]))


def type_names(input_set: str | None) -> list:
    """The panel columns the line on `input_set` standardizes (`type_scale`): `TYPES`, then the estimated height and
    weight (features.BODY_ESTIMATE) or their shuffled copies when the set reads them.

    Example: experiment 150's list gives the 22 of `TYPES`; experiment 151's the same and the two estimates."""
    extra = [*BODY_ESTIMATE, *BODY_ESTIMATE_PLACEBO]
    reads = [] if input_set is None else [name for name in extra if name in INPUT_SETS[input_set]]
    return [*TYPES, *reads]


def reads_team_rates(input_set: str | None) -> bool:
    """Whether the line on `input_set` reads any of his team's rates, so its inputs need the stint rows' counts.

    Example: "context_types_team_rates_centred" and "context_types_team_profile_centred" do,
    "context_and_types_centred" and None do not.
    """
    return input_set is not None and bool(set(ALL_TEAM_RATES) & set(INPUT_SETS[input_set]))


def reads_defence_only(input_set: str | None) -> bool:
    """Whether the line on `input_set` reads `DEFENCE_ONLY`, so its inputs need `defence_only_numbers`."""
    return input_set is not None and bool(set(DEFENCE_ONLY) & set(INPUT_SETS[input_set]))


def close_game_shares(stints: pd.DataFrame, side: str) -> pd.Series:
    """player_id -> his share of his team's possessions in close games less his share of all of them, on one end ("O"
    his offensive fives, "D" his defensive ones), both over the games he played, padded by `CLOSE_GAME_PAD` close-game
    team possessions toward 0.  A close game's possession is a stint row's `clutch` flag (swap_test: the last five
    minutes of the fourth quarter or overtime, the margin within 5).  A player whose games had none reads 0.

    Example: the module docstring's, +0.075."""
    five, team = (OFF, "team_off") if side == "O" else (DEF, "team_def")
    poss = stints.poss.to_numpy(float)
    close = poss * stints.clutch.to_numpy(float)
    games = stints.game_id.astype(str).to_numpy()
    teams = stints[team].to_numpy(dtype=np.int64)
    team_game = (pd.DataFrame({"team": teams, "game": games, "poss": poss, "close": close})
                 .groupby(["team", "game"], as_index=False)[["poss", "close"]].sum())
    long = pd.DataFrame({"player_id": stints[five].to_numpy(dtype=np.int64).ravel(), "team": np.repeat(teams, 5),
                         "game": np.repeat(games, 5), "poss": np.repeat(poss, 5), "close": np.repeat(close, 5)})
    his = long.groupby(["player_id", "team", "game"], as_index=False)[["poss", "close"]].sum()
    total = (his.merge(team_game, on=["team", "game"], suffixes=("", "_team"))
             .groupby("player_id")[["poss", "close", "poss_team", "close_team"]].sum())
    share = total.poss / total.poss_team.where(total.poss_team > 0, 1.0)
    close_share = (total.close / total.close_team.where(total.close_team > 0, 1.0)).where(total.close_team > 0, share)
    return ((close_share - share) * total.close_team / (total.close_team + CLOSE_GAME_PAD)).rename(CLOSE_GAME_SHARE)


def defence_only_numbers(stints: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """player_id -> `DEFENCE_ONLY`: his offensive rebound share from `rows` (his defense rows of the panel or of a
    fold's players file, the games the rating reads) and `close_game_shares` on defense from `stints`, the same
    games.  The season panel holds the raw rates the share is made of and a fold's players file the share itself, so it
    is built when missing (features.add_features), as the box-score prior builds it."""
    rows = rows.drop_duplicates("player_id")
    if "off_rebound_share" not in rows.columns:
        rows = add_features(rows.copy(), ["off_rebound_share"])
    share = rows.set_index("player_id").off_rebound_share.astype(float)
    out = pd.concat([share, close_game_shares(stints, "D")], axis=1)
    out.index.name = "player_id"
    return out[DEFENCE_ONLY]


def with_defence_only(frame: pd.DataFrame, numbers: pd.DataFrame, side: str, names=None) -> pd.DataFrame:
    """`frame` with `names` (`DEFENCE_ONLY` when not given) after its own columns: `numbers` on defense, a player
    missing one at its mean over the players of `frame` who have it, and at 0 when nobody has it; 0 for everyone on
    offense, a column the line weighs 0."""
    names = DEFENCE_ONLY if names is None else list(names)
    if side == "O":
        return frame.assign(**{name: 0.0 for name in names})
    out = frame.join(numbers[names], how="left")
    out[names] = out[names].fillna(out[names].mean()).fillna(0.0)
    return out


def reads_matchup_defence(input_set: str | None) -> bool:
    """Whether the line on `input_set` reads `MATCHUP_DEFENCE`, so its inputs need
    data/matchups.matchup_defence_inputs."""
    return input_set is not None and bool(set(MATCHUP_DEFENCE) & set(INPUT_SETS[input_set]))


def reads_products(input_set: str | None) -> bool:
    """Whether the line on `input_set` reads the products of two inputs (`PRODUCT_NAMES`)."""
    return input_set is not None and PRODUCT_NAMES[0] in INPUT_SETS[input_set]


def with_products(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame`, one end's `PRODUCT_BASE` inputs with a row per player, and `PRODUCT_NAMES` after them.  Each input is
    first put at mean 0 and standard deviation 1 over the rows and held inside +-`PRODUCT_CAP`; one that is the same
    for everybody reads 0 in every product.

    Example: assists of 2, 4 and 6 per 100 become -1.22, 0 and +1.22, and their squares 1.5, 0 and 1.5."""
    values = frame[INPUT_SETS[PRODUCT_BASE]].to_numpy(float)
    spread = values.std(axis=0)
    unit = np.clip((values - values.mean(axis=0)) / np.where(spread > 1e-9, spread, 1.0), -PRODUCT_CAP, PRODUCT_CAP)
    first, second = np.array(PRODUCT_PAIRS).T
    products = pd.DataFrame(unit[:, first] * unit[:, second], index=frame.index, columns=PRODUCT_NAMES)
    return pd.concat([frame, products], axis=1)


def heavy_columns(input_set: str | None, share: float = 1.0) -> rating_line.HeavyColumns | None:
    """Both ends' columns of the products in the line's sums, with their penalty and the share of their solved weights
    the line keeps (settings.PriorSettings.product_share); None for a list without them, which takes no share."""
    if not reads_products(input_set):
        if share != 1.0:
            raise ValueError(f"a share of the products' weights, {share:g}, is for a line that reads them; "
                             f"{input_set} does not")
        return None
    names = INPUT_SETS[input_set]
    at = rating_line.FITTED_PARTS + names.index(PRODUCT_NAMES[0]) + np.arange(len(PRODUCT_NAMES))
    return rating_line.HeavyColumns(columns=np.concatenate([at, at + len(names)]), penalty=PRODUCT_PENALTY,
                                    scale=float(share))


def faced_self_creation(stints: pd.DataFrame, creation: pd.Series, by_game: bool = False) -> pd.Series:
    """player_id -> over his defensive possessions in `stints`, the self-creation of the average attacker of the five
    he defended against: each stint row's mean of its offensive five's `creation` (player_id -> self-created shots per
    100, features.CREATION; an attacker without one is left out of his five's mean), weighted by the row's possessions.
    A row whose five has no value at all is left out, and so is a defender with no row left.  With `by_game` the same
    over each of his games apart, indexed by (player_id, game_id), the game id as text.

    Example: 60 possessions against a five averaging 9.0 and 40 against one averaging 6.5: (60 x 9.0 + 40 x 6.5) /
    100 = 8.0; in two games, 9.0 in the first and 6.5 in the second."""
    values = creation.reindex(stints[OFF].to_numpy(dtype=np.int64).ravel()).to_numpy(float).reshape(-1, 5)
    known = np.isfinite(values)
    count = known.sum(axis=1)
    five = np.where(known, values, 0.0).sum(axis=1) / np.where(count > 0, count, 1)
    poss = stints.poss.to_numpy(float)
    keep = (count > 0) & (poss > 0)
    frame = pd.DataFrame({"player_id": stints[DEF].to_numpy(dtype=np.int64)[keep].ravel(),
                          "top": np.repeat(five[keep] * poss[keep], 5), "bottom": np.repeat(poss[keep], 5)})
    keys = "player_id"
    if by_game:
        frame["game_id"] = np.repeat(stints["game_id"].astype(str).to_numpy()[keep], 5)
        keys = ["player_id", "game_id"]
    sums = frame.groupby(keys)[["top", "bottom"]].sum()
    return sums.top / sums.bottom


# ------------------------------------------------------------------------------- every booster's answer
@dataclass
class BoosterAnswers:
    """Every booster's answer for every player of one side, and, per bag, which answer never saw each player.

    player_ids   (n,) the players, in the order of the rows the boosters were asked about
    values       (n, M): column m is booster m's answer for every player
    choice       (n, B): for each of the B bags, the column of `values` whose booster never saw that row's player;
                 None for an out-of-bag prior, which has `weights` instead
    weights      (n, M) for an out-of-bag prior (box_prior.out_of_bag_weights): each row's weight on each column,
                 the boosters that never saw its player alike, summing to 1; None otherwise
    """
    player_ids: np.ndarray
    values: np.ndarray
    choice: np.ndarray | None
    weights: np.ndarray | None = None


def booster_answers(prior, rows: pd.DataFrame) -> BoosterAnswers:
    """Every booster of `prior` (box_prior.OutOfPlayerPrior, BaggedPrior or OutOfBagPrior) asked about every row of
    `rows`.

    Each bag gives 1 + n_folds columns: its full booster, then its fold boosters in order.  A player held out of a
    fold is answered for by that fold's booster, any other player by the bag's full booster, exactly as
    box_prior.predict chooses; so the mean over bags of each player's chosen answers is his box-score prior.  An
    out-of-bag prior gives a column per booster, and each player's prior is the mean of the columns whose resample did
    not draw him (`weights`).
    """
    if isinstance(prior, box_prior.OutOfBagPrior):
        matrix = rows[prior.inputs].to_numpy(float)
        ids = rows.player_id.to_numpy()
        return BoosterAnswers(player_ids=ids, values=np.column_stack([model.predict(matrix) for model in prior.models]),
                              choice=None, weights=box_prior.out_of_bag_weights(prior, ids))
    members = prior.members if isinstance(prior, box_prior.BaggedPrior) else [prior]
    matrix = rows[prior.inputs].to_numpy(float)
    ids = rows.player_id.to_numpy()
    columns, choice = [], []
    for member in members:
        full = len(columns)
        columns.append(member.full.predict(matrix))
        chosen = np.full(len(ids), full)
        for k, (model, held_out) in enumerate(zip(member.fold_models, member.held_out_players)):
            columns.append(model.predict(matrix) + 0.0)
            chosen[np.fromiter((pid in held_out for pid in ids), dtype=bool, count=len(ids))] = full + 1 + k
        choice.append(chosen)
    return BoosterAnswers(player_ids=ids, values=np.column_stack(columns), choice=np.column_stack(choice))


def _unseen_mean(numbers: np.ndarray, answers: BoosterAnswers) -> np.ndarray:
    """`numbers`, a row per player of `answers` and a column per booster, averaged over each row's answers from the
    boosters that never saw its player: one column per bag by `choice`, or every column by `weights`."""
    if answers.weights is not None:
        return (numbers * answers.weights).sum(axis=1) + 0.0
    return numbers[np.arange(len(numbers))[:, None], answers.choice].mean(axis=1)


def own_priors(answers: BoosterAnswers) -> pd.Series:
    """player_id -> his box-score prior: the mean over bags of the answers that never saw him."""
    return pd.Series(_unseen_mean(answers.values, answers), index=answers.player_ids)


# ------------------------------------------------------------------------------- the context numbers
def _positions(ids: np.ndarray, players: np.ndarray) -> np.ndarray:
    return np.searchsorted(ids, players)


def _aligned(ids: np.ndarray, answers: BoosterAnswers) -> np.ndarray:
    """`answers.values` with one row per id of `ids`, 0 for a player the boosters were not asked about (step 3 gives
    such a player a prior of 0 too: prior_rapm.aligned_prior)."""
    out = np.zeros((len(ids), answers.values.shape[1]))
    out[_positions(ids, answers.player_ids)] = answers.values
    return out


def _chosen(numbers: np.ndarray, ids: np.ndarray, answers: BoosterAnswers) -> np.ndarray:
    """Each answered player's number averaged over bags, every bag's read on the column that never saw him."""
    return _unseen_mean(numbers[_positions(ids, answers.player_ids)], answers)


KINDS = ("teammates_{}_on", "opponents_{}_on", "teammates_{}_bench", "opponents_{}_bench")


def pad_toward_level(number, possessions, level, sigma2: float) -> np.ndarray:
    """The pad of the module docstring: (n x number + k x level) / (n + k), k = sigma^2 / tau^2 by the method of
    moments over the players with possessions.  Everyone is at his level when the numbers show no spread beyond the
    noise; a player without possessions is at his level always.

    Example: two players with 100 possessions each, numbers +1 and -1 around a level of 0, sigma^2 50: tau^2 = 1 -
    50 x 0.01 = 0.5, k = 100, so both are padded halfway, to +0.5 and -0.5.
    """
    number, n, level = (np.asarray(value, dtype=float) for value in (number, possessions, level))
    played = n > 0
    if not played.any():
        return level.copy()
    tau2 = float(np.average((number[played] - level[played]) ** 2, weights=n[played])
                 - sigma2 * np.average(1.0 / n[played], weights=n[played]))
    k = sigma2 / tau2 if tau2 > 1e-12 else NO_SPREAD_K
    return shrink(number, n, k, level)


class _Entries:
    """The stint rows as the context numbers read them: each row twice, once for each of its fives (an entry: one team's
    five on the court, on either end, and the five it faced), and the sums a player's numbers are made of."""

    def __init__(self, stints: pd.DataFrame, ids: np.ndarray):
        off = stints[OFF].to_numpy(dtype=np.int64)
        de = stints[DEF].to_numpy(dtype=np.int64)
        n_entries = 2 * len(stints)
        entries = np.arange(n_entries)

        def incidence(columns, n_columns):
            return sp.csr_matrix((np.ones(columns.size), (np.repeat(entries, columns.size // n_entries),
                                                          columns.ravel())), shape=(n_entries, n_columns))

        self.weight = np.tile(stints.poss.to_numpy(dtype=float), 2)
        self.five = incidence(np.searchsorted(ids, np.vstack([off, de])), len(ids))
        self.faced = incidence(np.searchsorted(ids, np.vstack([de, off])), len(ids))
        team = np.concatenate([stints.team_off.to_numpy(dtype=np.int64), stints.team_def.to_numpy(dtype=np.int64)])
        games = np.tile(stints.game_id.astype(str).to_numpy(), 2)
        group, _ = pd.factorize(pd.Series(games) + ":" + pd.Series(team).astype(str))
        self.groups = incidence(group, int(group.max()) + 1)
        # his team's games: every (team, game) he was on the court in
        self.played = ((self.five.T @ self.groups) > 0).astype(float)
        team_code, _ = pd.factorize(team)
        self.teams = incidence(team_code, int(team_code.max()) + 1)
        self.team_weight = np.asarray(self.teams.T @ self.weight).ravel()
        self.mix = self.five.T @ sp.diags(self.weight) @ self.teams         # his possessions with each team
        self.on_weight = self.on(self.weight)
        self.bench_weight = np.maximum(self.bench(self.weight), 0.0)

    def on(self, values):
        """Each player's sum of `values` (one per entry, or entries x columns) over his entries on the court."""
        return np.asarray(self.five.T @ values)

    def bench(self, values):
        """The same over his team's entries in his games without him on the court."""
        return np.asarray(self.played @ (self.groups.T @ values)) - self.on(values)

    def level(self, per_entry):
        """Each player's team level of an entry's number (entries x columns): his teams' possession-weighted averages
        over all their entries, each team by his possessions with it."""
        team_average = (np.asarray(self.teams.T @ (self.weight[:, None] * per_entry))
                        / np.where(self.team_weight > 0, self.team_weight, 1.0)[:, None])
        return np.asarray(self.mix @ team_average) / np.where(self.on_weight > 0, self.on_weight, 1.0)[:, None]

    def numbers(self, values):
        """{kind: players x columns}: the four kinds of number of the module docstring, unpadded, for every column of
        `values` (players x columns of priors), and {"teammates", "opponents"}: their team levels."""
        lineup, against = self.five @ values, self.faced @ values          # an entry's five's priors, summed
        w = self.weight[:, None]
        on = np.where(self.on_weight > 0, self.on_weight, 1.0)[:, None]
        bench = np.where(self.bench_weight > 0, self.bench_weight, 1.0)[:, None]
        raw = {"teammates_{}_on": (self.on(w * lineup) - self.on_weight[:, None] * values) / (4.0 * on),
               "opponents_{}_on": self.on(w * against) / (5.0 * on),
               "teammates_{}_bench": self.bench(w * lineup) / (5.0 * bench),
               "opponents_{}_bench": self.bench(w * against) / (5.0 * bench)}
        return raw, {"teammates": self.level(lineup / 5.0), "opponents": self.level(against / 5.0)}

    def noise(self, prior: np.ndarray, keep: np.ndarray) -> dict:
        """{kind: sigma^2}, the noise of one possession of each kind of number (module docstring), on one prior per
        player, over the players at the positions `keep`.

        A player's number is a possession-weighted mean of its rows' values v; counting each row as one draw, its
        variance is sum w^2 (v - number)^2 / (sum w)^2, so sigma^2 = sum w^2 (v - number)^2 / sum w over everyone.
        With v = u - shift, sum w^2 (v - x)^2 = sum w^2 u^2 - 2 c sum w^2 u + c^2 sum w^2 for c = x + shift.
        """
        raw, _ = self.numbers(prior[:, None])
        lineup, against = self.five @ prior, self.faced @ prior
        w2 = self.weight ** 2
        parts = {"teammates_{}_on": (self.on, lineup / 4.0, prior / 4.0, self.on_weight),
                 "opponents_{}_on": (self.on, against / 5.0, 0.0, self.on_weight),
                 "teammates_{}_bench": (self.bench, lineup / 5.0, 0.0, self.bench_weight),
                 "opponents_{}_bench": (self.bench, against / 5.0, 0.0, self.bench_weight)}
        out = {}
        for kind, (total, u, shift, n) in parts.items():
            c = raw[kind][:, 0] + shift
            spread = total(w2 * u * u) - 2.0 * c * total(w2 * u) + c * c * total(w2)
            out[kind] = float(np.sum(spread[keep]) / max(np.sum(n[keep]), 1e-12))
        return out


def context_numbers(stints: pd.DataFrame, offence: BoosterAnswers, defence: BoosterAnswers,
                    pad: bool = True) -> pd.DataFrame:
    """player_id -> his eight context numbers (`CONTEXT`), padded toward his team's level (module docstring), for every
    player answered on both sides who played in `stints`.

    `stints` is swap_test.season_rows' columns game_id, team_off, team_def, poss, o1..o5, d1..d5, for the games the
    numbers may read.  `offence` and `defence` are `booster_answers` for the offensive and defensive boosters.  Each
    stint row counts once for the offence's five and once for the defence's five, by its possessions.  `pad` False
    gives the averages unpadded (the docstring example), a number without possessions at its level.
    """
    ids = np.unique(np.concatenate([stints[OFF].to_numpy(dtype=np.int64).ravel(),
                                    stints[DEF].to_numpy(dtype=np.int64).ravel(),
                                    offence.player_ids.astype(np.int64), defence.player_ids.astype(np.int64)]))
    rows = _Entries(stints, ids)
    keep = np.intersect1d(np.intersect1d(offence.player_ids, defence.player_ids), ids[rows.on_weight > 0])
    at = np.searchsorted(ids, keep)
    out = {}
    for prior, answers in (("offence", offence), ("defence", defence)):
        values = _aligned(ids, answers)
        raw, levels = rows.numbers(values)
        noise = rows.noise(values.mean(axis=1), at)
        for kind, number in raw.items():
            who = "teammates" if kind.startswith("teammates") else "opponents"
            n = (rows.on_weight if kind.endswith("_on") else rows.bench_weight)[at]
            chosen = pd.Series(_chosen(number, ids, answers), index=answers.player_ids).reindex(keep).to_numpy()
            level = pd.Series(_chosen(levels[who], ids, answers), index=answers.player_ids).reindex(keep).to_numpy()
            out[kind.format(prior)] = (pad_toward_level(chosen, n, level, noise[kind]) if pad
                                       else np.where(n > 0, chosen, level))
    frame = pd.DataFrame({name: out[name] for name in CONTEXT}, index=pd.Index(keep, name="player_id"))
    return frame


def _counts_read(stints: pd.DataFrame) -> np.ndarray:
    """(rows x counts): `TEAM_COUNTS` of the stint rows, then `TEAM_TAKEN`, each shot made plus missed."""
    taken = [(stints[f"{shot}_made"] + stints[f"{shot}_missed"]).to_numpy(dtype=float)
             for shot in ("threes", "twos", "free_throws")]
    zones = [stints[ZONE_COUNTS].to_numpy(dtype=float)] if _has_zones(stints) else []
    return np.column_stack([stints[TEAM_COUNTS].to_numpy(dtype=float), *taken, *zones])


def _has_zones(stints: pd.DataFrame) -> bool:
    """Whether the stint rows carry the shots by zone (swap_test.ZONE_COUNTS, experiment 139)."""
    return set(ZONE_COUNTS) <= set(stints.columns)


def _end_team_rates(rows: _Entries, stints: pd.DataFrame, side: str, pad: bool) -> dict:
    """{name: one number per player of `rows`}: `ALL_TEAM_RATES` on one end, "O" his team's offense and "D" the offense
    of the teams facing his (the module docstring), and `ZONE_RATES` when the rows carry the zones.  The noise of one
    possession is read as `_Entries.noise` reads it: each row one draw, sum over players and rows of w^2 (row value -
    his number)^2 over sum of his w, with w x row value the row's count x 100."""
    n_rows = len(stints)
    counts = (*TEAM_COUNTS, *TEAM_TAKEN, *(ZONE_COUNTS if _has_zones(stints) else ()))
    counted = np.zeros((2 * n_rows, len(counts)))
    weight = np.zeros(2 * n_rows)
    entries = slice(0, n_rows) if side == "O" else slice(n_rows, 2 * n_rows)
    counted[entries] = 100.0 * _counts_read(stints)
    weight[entries] = stints.poss.to_numpy(dtype=float)
    team_weight = np.asarray(rows.teams.T @ weight).ravel()
    team_rate = np.asarray(rows.teams.T @ counted) / np.where(team_weight > 0, team_weight, 1.0)[:, None]
    level = np.asarray(rows.mix @ team_rate) / np.where(rows.on_weight > 0, rows.on_weight, 1.0)[:, None]
    out = {}
    for where, total in (("on", rows.on), ("off", rows.bench)):
        behind = np.maximum(total(weight), 0.0)
        rate = total(counted) / np.where(behind > 0, behind, 1.0)[:, None]
        spread = (total(counted * counted) - 2.0 * rate * total(counted * weight[:, None])
                  + rate * rate * total(weight * weight)[:, None])
        noise = np.maximum(spread, 0.0).sum(axis=0) / max(float(behind.sum()), 1e-12)
        for at, count in enumerate(counts):
            out[f"team_{count}_{where}"] = (pad_toward_level(rate[:, at], behind, level[:, at], float(noise[at])) if pad
                                            else np.where(behind > 0, rate[:, at], level[:, at]))
    return out


def team_rate_numbers(stints: pd.DataFrame, pad: bool = True) -> dict:
    """{"O", "D"}: player_id -> his `ALL_TEAM_RATES` on that end, padded toward his team's season rate (the module
    docstring), for every player of `stints`.  A player of two teams takes each team's season rate by his possessions
    with it.

    `stints` is swap_test.season_rows' columns with its `TEAM_COUNTS`, for the games the numbers may read.  `pad` False
    gives the rates unpadded (the docstring example), a number without possessions at its level.
    """
    missing = [count for count in TEAM_COUNTS if count not in stints.columns]
    if missing:
        raise ValueError(f"the team rates read the stint rows' counts and these rows lack {missing}: "
                         "build them with swap_test.TEAM_COUNT_COLUMNS")
    ids = np.unique(np.concatenate([stints[OFF].to_numpy(dtype=np.int64).ravel(),
                                    stints[DEF].to_numpy(dtype=np.int64).ravel()]))
    rows = _Entries(stints, ids)
    index = pd.Index(ids, name="player_id")
    names = [*ALL_TEAM_RATES, *(ZONE_RATES if _has_zones(stints) else [])]
    out = {side: pd.DataFrame(_end_team_rates(rows, stints, side, pad), index=index)[names] for side in ("O", "D")}
    if _has_zones(stints):
        # the placebo: the same zone rates, each player handed another player's, one draw per end
        for draw, side in enumerate(("O", "D")):
            order = np.random.default_rng(SHUFFLE_DRAW + draw).permutation(len(index))
            out[side][SHUFFLED_ZONE_RATES] = out[side][ZONE_RATES].to_numpy()[order]
    return out


def with_team_rates(frame: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """`frame`, one row per player, with the columns of `rates` after its own.  A player missing them gets their mean
    over the players who have them, as `line_inputs` fills the context numbers."""
    out = frame.join(rates, how="left")
    out[list(rates.columns)] = out[list(rates.columns)].fillna(rates.mean())
    return out


def type_scale(rows: pd.DataFrame, names=None) -> dict:
    """{name: [mean, population standard deviation]} of each of `names` (`TYPES` when not given; `type_names` says
    which a line reads) over `rows`, one row per player-season (the panel's offense rows: its box counts, role and
    body are the same on both ends)."""
    names = TYPES if names is None else list(names)
    values = rows[names].astype(float)
    return {name: [float(values[name].mean()), float(values[name].std(ddof=0))] for name in names}


def standardised_types(rows: pd.DataFrame, scale: dict) -> pd.DataFrame:
    """player_id -> each column `scale` names, in its order (`TYPES` for every line before experiment 151), each
    (value - mean) / standard deviation with `scale`'s numbers; `rows` one per player."""
    names = list(scale)
    frame = rows.drop_duplicates("player_id").set_index("player_id")[names].astype(float)
    centre = pd.Series({name: scale[name][0] for name in names})
    spread = pd.Series({name: scale[name][1] for name in names}).replace(0.0, 1.0)
    return (frame - centre) / spread


def line_inputs(box: pd.Series, context: pd.DataFrame, other_box: pd.Series | None = None,
                types: pd.DataFrame | None = None) -> pd.DataFrame:
    """player_id -> the line's inputs for one side: his box-score prior on that side (raw sign), then his eight context
    numbers (`INPUTS`); with `types`, also his box-score prior on the other end and step 5's numbers
    (`INPUT_SETS["context_and_types"]`).  A player missing a number gets its mean over the players who have it (0
    for a standardized one)."""
    frame = pd.DataFrame({BOX: box.astype(float)}).join(context, how="left")
    frame[CONTEXT] = frame[CONTEXT].fillna(context.mean())
    frame.index.name = "player_id"
    if types is None:
        return frame[INPUTS]
    other = other_box.astype(float).reindex(frame.index)
    frame[OTHER_BOX] = other.fillna(other_box.astype(float).mean())
    frame = frame.join(types, how="left")
    names = list(types.columns)
    frame[names] = frame[names].fillna(0.0)
    return frame[[*INPUT_SETS["context_and_types"], *(name for name in names if name not in TYPES)]]


def three_inputs(box: pd.Series, context: pd.DataFrame, side: str) -> pd.DataFrame:
    """player_id -> the three-input prior's inputs for one side (`INPUT_SETS["own_teammates_opponents"]`): his
    box-score prior on that side, his teammates' priors on that side summed over the four, his opponents' priors on the
    other side summed over the five, both with him on the court.  A missing number is filled as `line_inputs` fills it.

    Example: on defense, teammates whose defensive priors average +0.5 sum to +2.0; opponents whose offensive priors
    average +0.2 sum to +1.0."""
    word, other = {"O": "offence", "D": "defence"}, {"O": "D", "D": "O"}[side]
    frame = pd.DataFrame({BOX: box.astype(float)}).join(context, how="left")
    frame[CONTEXT] = frame[CONTEXT].fillna(context.mean())
    out = pd.DataFrame({BOX: frame[BOX], SAME_TEAMMATES: 4.0 * frame[f"teammates_{word[side]}_on"],
                        OTHER_OPPONENTS: 5.0 * frame[f"opponents_{word[other]}_on"]}, index=frame.index)
    out.index.name = "player_id"
    return out


def centred(frame: pd.DataFrame, possessions: pd.Series) -> pd.DataFrame:
    """`frame` less each column's possession-weighted mean; `possessions` player_id -> his possessions on this end,
    0 for a player without them.

    Example: two players of 300 and 100 possessions with values 1.0 and 5.0 average 2.0 and become -1.0 and +3.0."""
    weight = possessions.reindex(frame.index).fillna(0.0).to_numpy(float)
    mean = (frame.to_numpy(float) * weight[:, None]).sum(axis=0) / weight.sum()
    return frame - mean


def side_inputs(box: dict, context: pd.DataFrame, types: pd.DataFrame | None = None,
                input_set: str | None = None, team_rates: dict | None = None,
                defence_only: pd.DataFrame | None = None, matchup_defence: pd.DataFrame | None = None) -> dict:
    """{"O", "D"}: `line_inputs` for each side, `box` {"O", "D"}: player_id -> box-score prior (raw sign); with
    `input_set` "own_teammates_opponents", `three_inputs` instead; with a set that reads team rates, the ones it names
    from `team_rate_numbers`' answer.  A set that reads step 5's numbers (`reads_types`) with no `types` given is
    refused: without them `line_inputs` would hand back the eight context numbers alone, and a line fitted on them would
    pass for the set it names.  So is a set that reads the team rates with no `team_rates` given, one that reads
    `DEFENCE_ONLY` with no `defence_only` (`defence_only_numbers`), and one that reads `MATCHUP_DEFENCE` with no
    `matchup_defence` (data/matchups.matchup_defence_inputs; a frame without rows for a season before the matchup box
    scores)."""
    if types is None and reads_types(input_set):
        raise ValueError(f"the line's inputs {input_set!r} read step 5's numbers and none were given: their "
                         "standardisation (`type_scale`) is missing")
    if team_rates is None and reads_team_rates(input_set):
        raise ValueError(f"the line's inputs {input_set!r} read the team's rates and none were given")
    if defence_only is None and reads_defence_only(input_set):
        raise ValueError(f"the line's inputs {input_set!r} read {DEFENCE_ONLY} and none were given")
    if matchup_defence is None and reads_matchup_defence(input_set):
        raise ValueError(f"the line's inputs {input_set!r} read {MATCHUP_DEFENCE} and none were given")
    if input_set == "own_teammates_opponents":
        return {side: three_inputs(pd.Series(box[side], dtype=float), context, side) for side in ("O", "D")}
    other = {"O": "D", "D": "O"}
    inputs = {side: line_inputs(pd.Series(box[side], dtype=float), context, pd.Series(box[other[side]], dtype=float),
                                types) for side in ("O", "D")}
    if reads_team_rates(input_set):
        inputs = {side: with_team_rates(frame, team_rates[side]) for side, frame in inputs.items()}
    if reads_defence_only(input_set):
        inputs = {side: with_defence_only(frame, defence_only, side) for side, frame in inputs.items()}
    if reads_matchup_defence(input_set):
        inputs = {side: with_defence_only(frame, matchup_defence, side, MATCHUP_DEFENCE)
                  for side, frame in inputs.items()}
    return _in_the_sets_order(inputs, input_set)


def _in_the_sets_order(inputs: dict, input_set: str | None) -> dict:
    """`side_inputs`' last step: the products of two inputs added when `input_set` reads them, and each end's columns
    in the set's order."""
    if reads_products(input_set):
        inputs = {side: with_products(frame) for side, frame in inputs.items()}
    if reads_team_rates(input_set) or reads_defence_only(input_set) or reads_matchup_defence(input_set):
        return {side: frame[INPUT_SETS[input_set]] for side, frame in inputs.items()}
    return inputs


# ------------------------------------------------------------------------------- the line, on swaps
def swap_targets(pairs: dict, ratings: pd.DataFrame) -> dict:
    """{side: `pairs[side]` with r replaced by d = r + (rating_a - rating_b)}, the line's target (module docstring).

    `pairs` is swap_adjust.residual_pairs on `ratings` (player_id, o, d in raw sign); a player the ratings lack was
    rated 0 there and is 0 here too.
    """
    by_player = ratings.set_index("player_id")
    out = {}
    for side, column in (("offense", "o"), ("defense", "d")):
        kept = pairs[side]
        rating = by_player[column]
        gap = (rating.reindex(kept.fifth_a.to_numpy()).fillna(0.0).to_numpy()
               - rating.reindex(kept.fifth_b.to_numpy()).fillna(0.0).to_numpy())
        out[side] = kept.assign(r=kept.r.to_numpy(dtype=float) + gap)
    return out


def held_back_grams(held: Season, ratings: pd.DataFrame, inputs: dict, n_folds: int,
                    added_back: pd.DataFrame | None = None) -> dict:
    """{side: swap_adjust.PairGrams}: one fold's share of the line's normal equations.

    `held` is the fold's held-back games (swap_test.prepare), `ratings` the fold's step-4 ratings in raw sign
    (player_id, o, d), `inputs` {"O", "D"}: `line_inputs` from the fit games.  A swap counts only if both players
    have inputs, and the swaps of each player fold are kept apart so his own swaps stay out of his own line.
    `added_back`, the numbers the target adds back to each swap's residual (`swap_targets`): `ratings` by default, or
    the fold's prior parts for the `LINE_TARGETS` "prior_part" (the module docstring).
    """
    pairs = swap_targets(swap_adjust.residual_pairs(held, ratings, swap_adjust.RESIDUAL_CONTEXT),
                         ratings if added_back is None else added_back)
    fold_of = swap_adjust.player_folds(np.union1d(inputs["O"].index.to_numpy(), inputs["D"].index.to_numpy()),
                                       n_folds)
    return {side: swap_adjust.pair_grams(pairs[side], inputs[key], fold_of, n_folds)
            for side, key in SIDE_KEYS.items()}


def missing_columns(grams: dict, season: int, input_set: str | None) -> list:
    """The columns of the line's sums that the rated season's solve leaves out (rating_line.coefficients' `left_out`):
    both ends' columns of each `MATCHUP_DEFENCE` input the rated season does not have, which is one with no spread on
    the defense end in the season's own sums.  [] for a list without those inputs, for a line fitted on swaps and for a
    season with no sums of its own, a season in progress.

    A rated season's line is fitted on other seasons.  Where those have an input the rated season lacks, the other
    inputs' weights are fitted beside it and sit where they would not sit alone, and the rated season would get them
    without the input they sit beside: experiment 147's first build moved 123 regulars of 1997-2017 by 0.1 or more on
    defense that way (notes/DECISIONS.md, "Seasons before 2018 move").  With the input left out, the season's line is
    the line of the list without it.  Only the season's own spread is read, never its results.

    Example: rating 2015 on the matchups list, both inputs read 0 for everyone, so its line is the line of the 58
    inputs an end without them and 0 on the two; rating 2020 leaves nothing out."""
    own = grams.get(season)
    if input_set is None or not isinstance(own, rating_line.RatingSums):
        return []
    names = list(INPUT_SETS[input_set])
    out = []
    for name in MATCHUP_DEFENCE:
        if name not in names:
            continue
        offence = rating_line.FITTED_PARTS + names.index(name)
        defence = offence + len(names)
        if own.Q[defence, defence] <= rating_line.NO_SPREAD * own.sw:
            out += [offence, defence]
            if reads_products(input_set):       # and every product he is in
                at = [names.index(product) for product in PRODUCT_NAMES if name in product.split(" x ")]
                out += [rating_line.FITTED_PARTS + end * len(names) + k for end in (0, 1) for k in at]
    return out


def season_coefficients(grams: dict, season: int, trainable: set, exclude_near: int, n_folds: int,
                        penalty: float, nearest: int = 0, half_life: float = 0.0,
                        input_set: str | None = None, product_share: float = 1.0) -> dict | None:
    """{"O", "D"}: the rated season's line, an array (n_folds + 1, len(INPUTS)): row k fitted without player fold k's
    swaps, the last row on every swap.  None when no season may train it.

    `grams` is {season: {side: PairGrams}}, or {season: rating_line.RatingSums} for a line fitted on the rating, both
    ends solved together and every row of the arrays the same; the line trains on the seasons more than `exclude_near`
    from the rated
    one that are trainable (swap_adjust.training_seasons: 0 in the product setting, 1 in the test setting).  With
    `nearest` = K, only the K of them closest to the rated season, the nearer first and on an equal distance the
    earlier, as step 4 picks its fold seasons (prior_shrink.fold_seasons_used; notes/DECISIONS.md, experiment 85).
    With `half_life` = H seasons, a line fitted on the rating counts each of them 0.5 ** (its distance from the rated
    season / H): the far seasons stay in and weigh less (`_line_parts`; experiment 141).  With `input_set`, the list
    the sums are over, a line fitted on the rating leaves out the inputs the rated season does not have
    (`missing_columns`).  With `product_share`, the products' weights are that share of what the solve gives them
    (`heavy_columns`).

    Example: rating 2020 in the test setting with nearest 8 trains on 2015-2018 and 2022-2025.
    Example: rating 2026 with a half-life of 8 counts 2018 a half and 2010 a quarter.
    """
    train = _line_seasons(grams, season, trainable, exclude_near, nearest)
    if not train:
        return None
    if isinstance(grams[train[0]], rating_line.RatingSums):
        return rating_line.coefficients(_line_parts(grams, season, train, half_life), n_folds, penalty,
                                        missing_columns(grams, season, input_set),
                                        heavy_columns(input_set, product_share))
    if half_life:
        raise ValueError("a half-life is for a line fitted on the rating; this one was fitted on lineup swaps")
    return {key: np.vstack([swap_adjust.type_coefficients([grams[other][side] for other in train], fold, penalty)
                            for fold in [*range(n_folds), None]])
            for side, key in SIDE_KEYS.items()}


def _line_seasons(grams: dict, season: int, trainable: set, exclude_near: int, nearest: int) -> list:
    """The seasons a rated season's line trains on (`season_coefficients`)."""
    train = swap_adjust.training_seasons(season, sorted(grams), trainable, exclude_near)
    if nearest:
        train = sorted(sorted(train, key=lambda other: (abs(other - season), other))[:int(nearest)])
    return train


def season_weight(other: int, season: int, half_life: float) -> float:
    """What a training season `other` counts in the line of the rated `season`: 0.5 ** (seasons between / `half_life`),
    1 without a half-life.

    Example: half-life 8, rated 2026: 2024 counts 0.84, 2018 0.50, 2010 0.25 and 2002 0.125."""
    if not half_life:
        return 1.0
    if half_life < 0:
        raise ValueError("a half-life is 0, every season the same, or a positive number of seasons")
    return float(0.5 ** (abs(int(other) - int(season)) / float(half_life)))


def _line_parts(grams: dict, season: int, train: list, half_life: float):
    """The sums of the seasons `train`, one at a time, each counted `season_weight`: as they are without a
    half-life."""
    for other in train:
        yield grams[other].scaled(season_weight(other, season, half_life)) if half_life else grams[other]


def box_score_positions(input_set: str) -> list:
    """Where the inputs read from a player's own stats sit in the line: everything but his teammates' and opponents'
    priors, the team rates and the products of two inputs.  `team_possession_share` is his own share of his team's
    possessions, so it is here."""
    others = {*CONTEXT, *ALL_TEAM_RATES, *ZONE_RATES, *SHUFFLED_ZONE_RATES, *PRODUCT_NAMES}
    return [at for at, name in enumerate(INPUT_SETS[input_set]) if name not in others]


def season_first_stage(grams: dict, season: int, trainable: set, exclude_near: int, n_folds: int, penalty: float,
                       nearest: int, input_set: str, half_life: float = 0.0) -> dict | None:
    """{"O", "D"}: the Box score column's weights for the rated season (rating_line.first_stage), on the same seasons as
    its line, each counted as the line counts it (`season_coefficients`' `half_life`), and without the inputs its line
    leaves out (`missing_columns`).  None when no season may train it, or when the line was fitted on swaps, whose
    sums have no such split."""
    train = _line_seasons(grams, season, trainable, exclude_near, nearest)
    if not train or not isinstance(grams[train[0]], rating_line.RatingSums):
        return None
    return rating_line.first_stage(_line_parts(grams, season, train, half_life), n_folds, penalty,
                                   box_score_positions(input_set), missing_columns(grams, season, input_set))


def season_early_weights(grams: dict, early: dict, season: int, trainable: set, exclude_near: int, penalty: float,
                         nearest: int, input_set: str, half_life: float = 0.0,
                         early_set: str = "twos_and_missed_games", product_share: float = 1.0) -> dict:
    """{"O", "D"}: {input or early_columns.GAP: early weight} for the rated season (early_columns.py): the early
    columns of `early_set` fitted beside the season's line, the line held as fitted (rating_line.beside_held), on the
    season-so-far folds of the seasons the line itself trains on, each counted as the line counts it.

    `grams` is {season: rating_line.RatingSums}, the line's own; `early` {season: [(share, RatingSums), ...]}, each
    season's season-so-far folds over each end's inputs and its gap (data.second_prior_files.load_early_sums).  A
    season the line trains on without such folds stops the fit: the early weights and the line must have seen the same
    seasons.  `product_share` is the line's own (`season_coefficients`), so the line held is the one the season is
    rated on.

    Example: rating 2027 in the product setting with a half-life of 8, the early weights come from the first tenth,
    quarter and half of each season 1997-2026, 2026 counted 0.92 and 2019 a half."""
    train = _line_seasons(grams, season, trainable, exclude_near, nearest)
    if not train or not isinstance(grams[train[0]], rating_line.RatingSums):
        raise ValueError(f"{season}: the early columns stand beside a line fitted on the rating, and none may be "
                         "fitted for this season")
    missing = [other for other in train if not early.get(other)]
    if missing:
        raise ValueError(f"{season}: no season-so-far sums for {missing}, which its line trains on")
    names = list(INPUT_SETS[input_set])
    chosen = early_columns.SETS[early_set]
    held = rating_line.every_weight(_line_parts(grams, season, train, half_life), penalty,
                                    missing_columns(grams, season, input_set),
                                    heavy_columns(input_set, product_share))
    parts = (early_columns.faded_sums(sums, share, names, chosen).scaled(season_weight(other, season, half_life))
             for other in train for share, sums in early[other])
    fitted = rating_line.beside_held(parts, held, penalty)
    out = {"O": {}, "D": {}}
    for (side, name, _), weight in zip(early_columns.early_positions(names, chosen), fitted):
        out[side][name] = float(weight)
    return out


def second_priors(inputs: pd.DataFrame, coefficients: np.ndarray, n_folds: int) -> pd.Series:
    """player_id -> x' beta, each player's line the one fitted without his player fold (player_id % n_folds)."""
    fold = inputs.index.to_numpy(dtype=np.int64) % int(n_folds)
    return pd.Series(np.einsum("ij,ij->i", inputs.to_numpy(float), coefficients[fold]), index=inputs.index)


def team_possessions(stints: pd.DataFrame, side: str) -> pd.DataFrame:
    """(player_id, team, poss): each player's possessions for each team on one end of `stints`, "O" on offense and
    "D" on defense (swap_adjust.team_possessions' layout)."""
    five, team = (OFF, "team_off") if side == "O" else (DEF, "team_def")
    long = pd.DataFrame({"player_id": stints[five].to_numpy(dtype=np.int64).ravel(),
                         "team": np.repeat(stints[team].to_numpy(dtype=np.int64), 5),
                         "poss": np.repeat(stints.poss.to_numpy(dtype=float), 5)})
    return long.groupby(["player_id", "team"], as_index=False).poss.sum()


def hold_team_totals(line: pd.Series, anchor: pd.Series, team_poss: pd.DataFrame) -> pd.Series:
    """player_id -> the anchor plus the line's deviation from it, every team's players moved by one amount so each
    team's possession-weighted total is the anchor's (module docstring; the anchor is b x box-score prior).  A player
    without possessions on this end keeps the line.

    Example: one team, two players of 600 and 400 possessions whose line is +1.0 and 0.0 above their anchor: the
    team's mean deviation is 0.6, so they end +0.4 and -0.6 above it, 0.6 x 0.4 - 0.4 x 0.6 = 0, the gap of 1.0 kept.
    """
    anchor = anchor.reindex(line.index).astype(float)
    deviation = line - anchor
    ids, player = np.unique(team_poss.player_id.to_numpy(dtype=np.int64), return_inverse=True)
    teams, team = np.unique(team_poss.team.to_numpy(dtype=np.int64), return_inverse=True)
    possessions = np.zeros((len(teams), len(ids)))
    np.add.at(possessions, (np.asarray(team).ravel(), np.asarray(player).ravel()), team_poss.poss.to_numpy(float))
    mix = (possessions / np.where(possessions.sum(axis=0) > 0, possessions.sum(axis=0), 1.0)).T
    own = deviation.reindex(ids).fillna(0.0).to_numpy(float)
    shift = np.linalg.solve(possessions @ mix, possessions @ own)
    moved = pd.Series(own - mix @ shift, index=ids).reindex(line.index)
    return anchor + moved.fillna(deviation)


def hold_spread(line: pd.Series, anchor: pd.Series, team_poss: pd.DataFrame) -> tuple[pd.Series, float]:
    """(player_id -> the line with its spread inside teams held to the anchor's, the factor): step 5's
    `swap_adjust.hold_spread_within` on one season and side, each player on his main team, the team he had the most
    possessions for on this end, weighted by his possessions on this end.  Every main team's possession-weighted mean
    stays, and so does the order inside it; a player without possessions on this end keeps the line.

    Example: one team, two players of equal possessions whose anchor is +1 and -1 and whose line is +3 and -1: the
    team's mean is +1, the anchor's spread about its mean 1 and the line's 4, so the factor is 1/2: they end +2 and 0.
    """
    order = team_poss.sort_values(["player_id", "poss", "team"], ascending=[True, False, True])
    main = order.drop_duplicates("player_id").set_index("player_id").team
    possessions = team_poss.groupby("player_id").poss.sum()
    ids = line.index
    team = main.reindex(ids).to_numpy(dtype=float)
    weight = possessions.reindex(ids).fillna(0.0).to_numpy(float)
    held, factor = swap_adjust.hold_spread_within(line.to_numpy(float), anchor.reindex(ids).to_numpy(float), weight,
                                                  team)
    return pd.Series(held, index=ids), factor


def adjustments(values: dict, inputs: dict, coefficients: dict, n_folds: int, first_stage: dict | None = None,
                team_poss: dict | None = None) -> dict:
    """{"O", "D"}: {player_id: c}, what the swaps' lesson adds to the box-score part in a second prior (the module
    docstring: second prior = b x box-score prior + c).  `values` and `inputs` are `season_second_priors`' two answers,
    so the box-score prior here is the one the line read, centered where the line's inputs are.  Team totals held, c
    adds
    up to 0 on each team, so it only moves credit between teammates.

    With `first_stage` (`season_first_stage`) and `team_poss` ({"O", "D"}: `team_possessions`), the box-score part is
    that column's line instead, each team's total still b x box-score prior: his own stats learned alone, and c the
    rest of the same second prior.  Only the split changes: box-score part + c is the second prior either way."""
    out = {}
    for side, frame in inputs.items():
        weight = coefficients[side][frame.index.to_numpy(dtype=np.int64) % int(n_folds), 0]
        part = pd.Series(weight * frame[BOX].to_numpy(float), index=frame.index)
        if first_stage is not None:
            part = hold_team_totals(second_priors(frame, first_stage[side], n_folds), part, team_poss[side])
        out[side] = (pd.Series(values[side]).reindex(frame.index) - part).to_dict()
    return out


def season_second_priors(stints: pd.DataFrame, answers: dict, box: dict, coefficients: dict,
                         n_folds: int, team_totals: str = "held",
                         types: pd.DataFrame | None = None, input_set: str | None = None,
                         defence_rows: pd.DataFrame | None = None,
                         missed_games_gap: bool = False,
                         matchup_defence: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """({"O", "D"}: {player_id: second prior}, {"O", "D"}: the inputs it came from) for one rated season.

    `answers` is {"O", "D"}: `booster_answers` for the players the context reads; `box` {"O", "D"}: {player_id:
    box-score prior} for the players step 3 rates, the step-2 values themselves; `coefficients`
    `season_coefficients`; `team_totals` one of `TEAM_TOTALS`, each team's total read on `stints`' possessions;
    `types`, with the line on `INPUT_SETS["context_and_types"]`, `standardised_types` of the same games; `input_set`
    the line's inputs, read from `types` when not given; a set of `CENTRED_SETS` is centered on the season (`centred`);
    `defence_rows`, with a set that reads `DEFENCE_ONLY`, the season's defense rows of the same games;
    `matchup_defence`, with a set that reads `MATCHUP_DEFENCE`, data/matchups.matchup_defence_inputs of the same
    games.  With `missed_games_gap`, each end's inputs end with the player's missed-games gap on `stints`
    (early_columns.with_gap), and `coefficients` must carry its weight in a last column
    (early_columns.extended_line): a season in progress short of three quarters with the early columns on, and no
    other.
    """
    if team_totals not in TEAM_TOTALS:
        raise ValueError(f"team totals are one of {TEAM_TOTALS}, not {team_totals!r}")
    context = context_numbers(stints, answers["O"], answers["D"])
    values = {}
    team_rates = team_rate_numbers(stints) if reads_team_rates(input_set) else None
    defence_only = None
    if reads_defence_only(input_set):
        if defence_rows is None:
            raise ValueError(f"the line's inputs {input_set!r} read {DEFENCE_ONLY}: the defense rows are missing")
        defence_only = defence_only_numbers(stints, defence_rows)
    inputs = side_inputs(box, context, types, input_set, team_rates, defence_only, matchup_defence)
    if missed_games_gap:
        inputs = {side: early_columns.with_gap(frame, stints, side) for side, frame in inputs.items()}
    if input_set in CENTRED_SETS:
        inputs = {side: centred(frame, team_possessions(stints, side).groupby("player_id").poss.sum())
                  for side, frame in inputs.items()}
    for side in ("O", "D"):
        if np.asarray(coefficients[side]).shape[1] != inputs[side].shape[1]:
            raise ValueError(f"the line has {np.asarray(coefficients[side]).shape[1]} weights for "
                             f"{inputs[side].shape[1]} inputs: the missed-games gap and its weight go together")
        line = second_priors(inputs[side], coefficients[side], n_folds)
        if team_totals in ("held", "spread_held"):
            # the line's own box-score part, b x box-score prior, b from the line his player fold reads
            weight = coefficients[side][inputs[side].index.to_numpy(dtype=np.int64) % int(n_folds), 0]
            anchor = pd.Series(weight * inputs[side][BOX].to_numpy(float), index=inputs[side].index)
            team_poss = team_possessions(stints, side)
            line = hold_team_totals(line, anchor, team_poss)
            if team_totals == "spread_held":
                line, _ = hold_spread(line, anchor, team_poss)
        values[side] = line.to_dict()
    return values, inputs
