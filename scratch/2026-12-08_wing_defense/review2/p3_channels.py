"""Review 2, probe 3: where in the points does the lean live?

The defensive ratings are fitted to a target that is not the points as scored: free throws count at the shooter's
expected rate and three quarters of the opponents' three-point makes over the shooters' own percentages are taken off
(PIPELINE.md, step 1; data/shots.def_three_design).  The held-back miss of the study is in points as scored.  So the
miss splits exactly into three parts, a stint at a time:

  target miss   the defense target minus the two rating sums: what the rating was fitted to predict
  three part    the three-point makes over the shooters' own percentages that the target takes off (x 0.75 x 3)
  ft luck       made free throws minus the shooters' expected ones

and a lean on the miss is the sum of the leans on the three.  A second split, of the points as scored and with the
rating sums free (run 'width free'), by channel: two-point percentage, three-point percentage and free-throw
percentage against the league's, and everything else (shot volume and mix: turnovers, rebounds, fouls drawn).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402
from rv import lean, wd  # noqa: E402
import p2_fits  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

DEF = "points_with_expected_opponent_threes_late_as_scored"
FT = "points_with_expected_free_throws"
PARTS = ("miss", "target_miss", "three_part", "ft_luck")
CHANNELS = ("ch_two_pct", "ch_three_pct", "ch_ft_pct", "ch_volume_mix")
RATES = ("tov_per100", "fta_per100", "fg3a_per100", "rim_fga_per100", "fga_per100")


def components(g: pd.DataFrame, idx: np.ndarray, designs: dict, league: dict) -> dict:
    pts, ft, dfn = (designs[k].y[idx] for k in ("pts", "ft", "def"))
    so, sd = g.rating_sum_off.to_numpy(float), g.rating_sum_def.to_numpy(float)
    assert np.allclose(pts, g.y.to_numpy(float), atol=1e-2), "the design's rows do not match the held-back stints"
    c = designs["pts"].counters.iloc[idx]
    poss = c.poss.to_numpy(float)
    two_m, two_a = (c.fgm - c.fg3m).to_numpy(float), (c.fga - c.fg3a).to_numpy(float)
    out = {"miss": pts - so - sd, "target_miss": dfn - so - sd, "three_part": ft - dfn, "ft_luck": pts - ft}
    out["ch_two_pct"] = 100 * 2 * (two_m - league["p2"] * two_a) / poss
    out["ch_three_pct"] = 100 * 3 * (c.fg3m.to_numpy(float) - league["p3"] * c.fg3a.to_numpy(float)) / poss
    out["ch_ft_pct"] = 100 * (c.ftm.to_numpy(float) - league["pf"] * c.fta.to_numpy(float)) / poss
    out["ch_volume_mix"] = pts - out["ch_two_pct"] - out["ch_three_pct"] - out["ch_ft_pct"]
    out["tov_per100"] = 100 * c.tov.to_numpy(float) / poss
    out["fta_per100"] = 100 * c.fta.to_numpy(float) / poss
    out["fg3a_per100"] = 100 * c.fg3a.to_numpy(float) / poss
    out["rim_fga_per100"] = 100 * c.fga_rim.to_numpy(float) / poss
    out["fga_per100"] = 100 * c.fga.to_numpy(float) / poss
    return out


def main() -> int:
    use_utf8()
    wd.low_priority()
    from openrapm.data.designs import DesignCache
    started = time.time()
    rows = []
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        tables = {s: rv.raw_tables(s) for s in rv.SEASONS}
        for season in rv.SEASONS:
            designs = {"pts": cache.season(season, "pts"), "ft": cache.season(season, FT),
                       "def": cache.season(season, DEF)}
            c = designs["pts"].counters
            league = {"p2": float((c.fgm - c.fg3m).sum() / (c.fga - c.fg3a).sum()),
                      "p3": float(c.fg3m.sum() / c.fg3a.sum()), "pf": float(c.ftm.sum() / c.fta.sum())}
            at = designs["pts"].rows.reset_index()
            place = pd.Series(at["index"].to_numpy(), index=pd.MultiIndex.from_arrays(
                [at["stint"].to_numpy(np.int64), at.is_home_off.to_numpy().astype(np.int64)]))
            data = rv.load_season(season)
            by_fold = {(r, f): t for t, (r, f) in zip(tables[season], [(r, f) for r in range(3) for f in range(4)])}
            lagged = p2_fits.season_mean(tables[season - 1], "assignment") if season - 1 in tables else None
            names = (*PARTS, *CHANNELS, *RATES)
            pieces = {name: [] for name in names}
            for fold in data.folds:
                g = fold.stints
                key = pd.MultiIndex.from_arrays([g.stint.to_numpy(np.int64), g.is_home_off.to_numpy().astype(np.int64)])
                idx = place.reindex(key).to_numpy()
                assert np.isfinite(idx).all()
                comp = components(g, idx.astype(np.int64), designs, league)
                gap = np.abs(comp["miss"] - comp["target_miss"] - comp["three_part"] - comp["ft_luck"]).max()
                assert gap < 1e-6, gap
                block = fold.project(np.column_stack([comp[name] for name in names]))
                for j, name in enumerate(names):
                    pieces[name].append(block[:, j])
            for name in names:
                data.y[name] = np.concatenate(pieces[name])
                data.free[name] = data.free["shipped"]
            assert np.allclose(data.y["miss"], data.y["shipped"], atol=1e-3)
            columns = rv.columns_from(
                lambda k, fold: p2_fits.z_of(by_fold[(fold.repeat, fold.fold)][2], fold.poss, lagged), p2_fits.NAMES)
            both = rv.both
            models = {"assignment alone": both("a"), "top or bottom": both("a_pos", "a_neg"),
                      "inside groups": both("a_perim", "a_big", "bigflag"), "guarded alone": both("g"),
                      "fifths": both("q1", "q2", "q4", "q5"),
                      "beside everything": both("a", "faced", "starts", *rv.BOX, *rv.ROLE, "height_guarded", "bigflag"),
                      "last season's assignment": both("a_lag")}
            rows += rv.signed(data.fit(columns, models, stages=names), season=season)
            print(f"  {season} ({time.time() - started:.0f}s) league two {league['p2']:.3f} three {league['p3']:.3f} "
                  f"ft {league['pf']:.3f}", flush=True)
    frame = pd.DataFrame(rows)
    frame = frame[~(frame.model.str.contains("last season") & (frame.season == 2018))]
    frame.to_csv(rv.OUT / "p3_seasons.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 600)
    table = rv.across(frame, ["stage", "run", "model", "trait", "end"])
    show = table[table.trait.isin(["a", "a_pos", "a_neg", "a_perim", "g", "q1", "q5", "a_lag"])]
    for end in ("defense", "offense"):
        print(f"\n== {end}: the miss in points as scored and its three exact parts.  Positive = better than rated "
              f"(defense: fewer points allowed in that part)")
        part = show[(show.end == end) & show.stage.isin(PARTS)]
        wide = part.pivot_table(index=["run", "model", "trait"], columns="stage", values=["mean", "se", "above0"],
                                sort=False)
        wide = wide.reorder_levels([1, 0], axis=1)[[(s, k) for s in PARTS for k in ("mean", "se", "above0")]]
        print(wide.round(3).to_string())
    print("\n== defense, run 'width free': the points as scored by channel.  Positive = the opponents score FEWER "
          "points through that channel with high-trait defenders on the floor")
    part = show[(show.end == "defense") & show.stage.isin(CHANNELS) & (show.run == "width free")]
    wide = part.pivot_table(index=["model", "trait"], columns="stage", values=["mean", "se", "above0"], sort=False)
    wide = wide.reorder_levels([1, 0], axis=1)[[(s, k) for s in CHANNELS for k in ("mean", "se", "above0")]]
    print(wide.round(3).to_string())
    print("\n== defense, run 'width free': opponents' counts per 100 possessions.  Positive = FEWER of them with "
          "high-trait defenders on the floor")
    part = show[(show.end == "defense") & show.stage.isin(RATES) & (show.run == "width free")]
    wide = part.pivot_table(index=["model", "trait"], columns="stage", values=["mean", "se"], sort=False)
    wide = wide.reorder_levels([1, 0], axis=1)[[(s, k) for s in RATES for k in ("mean", "se")]]
    print(wide.round(3).to_string())
    print(f"\ndone in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
