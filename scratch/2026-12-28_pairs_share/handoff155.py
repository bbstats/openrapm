"""notes/HANDOFF.md after experiment 155: the NEXT section replaced by its result, and the lines that named it."""
from pathlib import Path

DONE = """## NEXT: nothing is registered or approved (written 2026-12-28, 2:45 AM)

The owner picks. Rank 3 of the 2026-12-26 list is done, below; ranks 2 and 4 are done too, further down. Left on it: rank 1, new
inputs in pairs, and rank 5, big men rated too low on defense, about 0.5 on held-back games. The other open leads are under
"Leads, none started". **The next experiment number is 156, the next sheet row 168.**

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
  2026-12-28 {dry}.
- **Worth keeping:** `scratch/2026-12-28_pairs_share/rate_saved.py` rates 30 seasons on a saved box-score prior in 12 minutes in
  place of 89, one thread, equal to the last digit: for any test of Box Adj that leaves the box-score prior alone.
  `build155.sh` then runs the chain with `SKIP_BUILD=1`; a whole build takes 75 minutes. `verdict155.py` reads the rule.
- **Side files safe to delete,** about 2.2 GB each: `outputs/prior_models_share155a.pkl`, `outputs/prior_models_share155b.pkl`.

"""


def main(dry: str) -> None:
    path = Path("notes/HANDOFF.md")
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    start = text.index("## NEXT, not started (written 2026-12-27)")
    end = text.index("## DONE 2026-12-27, read only: off-court plus-minus")
    text = text[:start] + DONE.replace("{dry}", dry) + text[end:]
    for old, new in (
            ("`experiments/runs.csv`, sheet row 165; **the next experiment number is 155, the next sheet row 166.**",
             "`experiments/runs.csv`, sheet row 165."),
            ("inputs in pairs, narrowing only the pairs' part (NEXT above), the off-court lean",
             "inputs in pairs, narrowing only the pairs' part (experiment 155 above), the off-court lean")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
