"""What can be checked of the dribble and touch-time counts in 2018-19 and 2025-26, against 2014-15.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f11_eras_check.py

Per shooter-quarter, twos and threes apart: do the served ranges add up to the play-by-play's attempts; the share of
attempts in no range; the mix of ranges; the share of attempts forced outright (a shooter-quarter's twos or threes
all in one range).  2014-15: the 3 dates of f1_pull.py, where 7+ dribbles and 6+ s touch were not asked (the rest of
the play-by-play's attempts), so its adding-up check is not available.

writes f11_eras_check.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ask import load as load_answer, table  # noqa: E402
from fcommon import SHARED  # noqa: E402

SPEC = {
    2015: (["2014-12-05", "2015-01-16", "2015-02-25"],
           {"dribble": ["d0", "d1", "d2", "d3_6", None], "touch": ["t_lt2", "t2_6", None]}),
    2019: (["2018-12-19", "2019-02-02"],
           {"dribble": ["d0", "d1", "d2", "d3_6", "d7p"], "touch": ["t_lt2", "t2_6", "t6p"]}),
    2026: (["2025-12-23", "2026-02-11"],
           {"dribble": ["d0", "d1", "d2", "d3_6", "d7p"], "touch": ["t_lt2", "t2_6", "t6p"]}),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    rows = []
    for season, (dates, kinds) in SPEC.items():
        gl = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
        date_of = dict(zip(gl.GAME_ID, pd.to_datetime(gl.GAME_DATE).dt.strftime("%Y-%m-%d")))
        fl = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet",
                             columns=["game_id", "period", "person_id", "action_type", "shot_value"])
        fl = fl[fl.action_type.isin(["Made Shot", "Missed Shot"]) & (fl.period <= 4)].copy()
        fl["date"] = fl.game_id.map(date_of)
        fl = fl[fl.date.isin(dates)]
        pbp = fl.groupby(["date", "period", "person_id", "shot_value"]).size()
        for kind, keys in kinds.items():
            cells = {}
            for date in dates:
                for q in "1234":
                    for j, k in enumerate(keys):
                        if k is None:
                            continue
                        t = table(load_answer(f"{season}/{date}/{kind}__{k}_q{q}"))
                        if t is None:
                            raise SystemExit(f"missing {season} {date} {kind} {k} q{q}")
                        for r in t.itertuples():
                            for v, col in ((2, "FG2A"), (3, "FG3A")):
                                cells.setdefault((date, int(q), int(r.PLAYER_ID), v), np.zeros(len(keys)))[j] += \
                                    getattr(r, col)
            n_att = int(pbp.sum())
            mix = np.zeros(len(keys))
            in_range, exact_units, units, forced = 0, 0, 0, 0
            for (date, q, p, v), n in pbp.items():
                c = cells.get((date, q, p, v), np.zeros(len(keys))).copy()
                if keys[-1] is None:
                    c[-1] = n - c[:-1].sum()
                units += 1
                exact_units += int(c.sum() == n)
                in_range += min(int(c.sum()), n)
                if c.sum() == n and (c > 0).sum() == 1:
                    forced += n
                mix += c
            extra = sum(c.sum() for key, c in cells.items() if key not in pbp.index)
            r = dict(season=season, field=kind, dates=len(dates), attempts=n_att, shooter_quarter_values=units,
                     ranges_add_up=exact_units / units if keys[-1] is not None else np.nan,
                     share_with_no_range=1 - in_range / n_att if keys[-1] is not None else np.nan,
                     served_attempts_of_players_with_no_pbp_attempt=int(extra),
                     forced_outright=forced / n_att)
            for j, k in enumerate(keys):
                r[f"mix_{j}"] = mix[j] / mix.sum()
            rows.append(r)
            print(r, flush=True)
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(HERE / "f11_eras_check.csv", index=False)


if __name__ == "__main__":
    main()
