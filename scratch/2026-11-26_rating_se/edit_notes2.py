"""One-off: the standard errors are published (run once)."""
from pathlib import Path

handoff = Path("notes/HANDOFF.md")
text = handoff.read_text(encoding="utf-8")
start = text.index("## Waiting on the owner, 2026-11-26: the word to publish the ratings' standard errors")
end = text.index("## Start here (updated 2026-11-24, afternoon)")
NEW = """## PUBLISHED 2026-11-26, main 473c6b0: the ratings' standard errors (the owner: "publish")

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

"""
handoff.write_text(text[:start] + NEW + text[end:], encoding="utf-8", newline="\n")
decisions = Path("notes/DECISIONS.md")
decisions.write_text(decisions.read_text(encoding="utf-8").rstrip("\n") + """

**PUBLISHED 2026-11-26, main 473c6b0** (the owner: "publish").  The header is SE, the owner's choice over ±, and the
hover line the owner's approved wording: "Standard error: sampling noise from this season's games. Does not cover
model bias."  Corrected on the way: the number does include the noise in a player's box score stats, the larger half
of it; what it leaves out is bias, the model wrong the same way in every one of the 30 ratings.
""", encoding="utf-8", newline="\n")
