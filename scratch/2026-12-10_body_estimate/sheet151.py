"""Read-only: experiment 151's tables for the results sheet, as JSON rows, one list per tab.

Within-season from check 151's seasons file (outputs/csv/wowy_est151_seasons.csv), year over year from check 63's
files (outputs/yoy_<tag>.parquet), the eye check from the season ratings and the panel's listings.

    .venv/Scripts/python -I scratch/2026-12-10_body_estimate/sheet151.py OUT.json
"""
import json
import sys

import numpy as np
import pandas as pd

ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30 seasons", 1997, 2026))
LABEL = {"est151a": "estimate in Box Adj", "est151as": "shuffled copy in Box Adj",
         "est151p": "estimate in the box-score prior", "est151s": "shuffled copy in the box-score prior",
         "oncourt150": "without height and weight", "wing149": "today, with height and weight"}
COPY = {"est151a": "est151as", "est151p": "est151s"}
BANDS = ((0, 74, "6'2\" or shorter"), (75, 78, "6'3\" to 6'6\""), (79, 81, "6'7\" to 6'9\""), (82, 99, "6'10\" or taller"))


def r(value, digits=3):
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def summary(diff: pd.Series) -> list:
    """By era: the mean change, its standard error, seasons better, of."""
    out = []
    for era, first, last in ERAS:
        part = diff[(diff.index >= first) & (diff.index <= last)].dropna()
        se = part.std(ddof=1) / np.sqrt(len(part)) if len(part) > 1 else np.nan
        out.append([era, r(part.mean()), r(se), int((part < 0).sum()), len(part)])
    return out


def within_season() -> tuple[list, list]:
    seasons = pd.read_csv("outputs/csv/wowy_est151_seasons.csv")
    shipped = seasons[(seasons.stage == "step4") & (seasons.slice == "all")]
    errors = shipped.pivot(index="season", columns="system", values="error")
    rows = [["build", "against", "era", "change", "standard error", "seasons better", "of"]]
    pairs = [(b, "oncourt150") for b in ("est151a", "est151as", "est151p", "est151s", "wing149")]
    pairs += [("est151a", "est151as"), ("est151p", "est151s"), ("est151a", "wing149"), ("est151p", "wing149"),
              ("oncourt150", "wing149")]
    for build, against in pairs:
        for line in summary(errors[build] - errors[against]):
            rows.append([LABEL[build], LABEL[against], *line])
    def means(diff: pd.Series) -> list:          # unrounded, for the shares
        return [diff[(diff.index >= first) & (diff.index <= last)].mean() for _, first, last in ERAS]

    cost = means(errors["oncourt150"] - errors["wing149"])
    rule = [["build", "better than without height and weight in every era", "better than its shuffled copy in "
             "every era", "passes", "share of the removal's cost back, 1997-2006", "2007-2016", "2017-2026",
             "all 30 seasons"]]
    for arm, copy in COPY.items():
        own = summary(errors[arm] - errors["oncourt150"])
        theirs = summary(errors[copy] - errors["oncourt150"])
        better = all(own[i][1] < 0 for i in range(3))
        beyond = all(own[i][1] < theirs[i][1] for i in range(3))
        back = means(errors[arm] - errors["oncourt150"])
        shares = [f"{-back[i] / cost[i]:.0%}" for i in range(4)]
        rule.append([LABEL[arm], "yes" if better else "no", "yes" if beyond else "no",
                     "yes" if better and beyond else "no", *shares])
    return rows, rule


def year_over_year() -> list:
    rows = [["build", "against", "width", "direction", "era", "change", "standard error", "seasons better", "of"]]
    plans = [("est151a", "oncourt150", "matched", "matchedest151a_vs150"),
             ("est151as", "oncourt150", "matched", "matchedest151as_vs150"),
             ("est151p", "oncourt150", "matched", "matchedest151p_vs150"),
             ("est151s", "oncourt150", "matched", "matchedest151s_vs150"),
             ("est151a", "oncourt150", "as built", "est151a_vs150"),
             ("est151a", "wing149", "matched", "matchedest151a"),
             ("est151p", "wing149", "matched", "matchedest151p")]
    names = {"both": "both", "prev": "from the season before", "next": "from the season after"}
    for build, against, width, tag in plans:
        frame = pd.read_parquet(f"outputs/yoy_{tag}.parquet")
        frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
        frame[["name", "direction"]] = frame.system.str.split(":", expand=True)
        keys = ["held_out", "train", "direction"]
        mine = frame[frame.name == tag].set_index(keys)["tg"]
        base = frame[frame.name == "incumbent"].set_index(keys)["tg"]
        diff = (mine - base).reset_index()
        for direction in ("both", "prev", "next"):
            part = diff if direction == "both" else diff[diff.direction == direction]
            season = part.groupby("held_out")["tg"].mean()
            eras = summary(season) if direction == "both" else [summary(season)[-1]]
            for line in eras:
                rows.append([LABEL[build], LABEL[against], width, names[direction], *line])
    return rows


def ratings(name: str) -> pd.DataFrame:
    return pd.read_parquet(f"outputs/season_ratings_{name}.parquet")


def eye_check() -> tuple[list, list, list, list]:
    today, without, estimate = ratings("wing149"), ratings("oncourt150"), ratings("est151a")
    keys = ["player_id", "season"]
    cols = ["rating_off", "rating_def", "rating_total"]
    both = (today[[*keys, "player_name", "poss_off", "poss_def", *cols]]
            .merge(without[[*keys, *cols]], on=keys, suffixes=("", "_without"))
            .merge(estimate[[*keys, *cols]].rename(columns={c: f"{c}_estimate" for c in cols}), on=keys))
    season = both[both.season == 2026].copy()
    for suffix in ("", "_without", "_estimate"):
        season[f"rank{suffix}"] = season[f"rating_total{suffix}"].rank(ascending=False, method="first").astype(int)
    top = season[(season["rank"] <= 20) | (season.rank_without <= 20) | (season.rank_estimate <= 20)]
    top = top.sort_values("rank_estimate")
    top20 = [["player", "offensive possessions", "rank today", "total today", "rank without height and weight",
              "total without", "rank with the estimate", "offense with the estimate", "defense with the estimate",
              "total with the estimate", "total, estimate less today"]]
    for _, p in top.iterrows():
        top20.append([p.player_name, int(p.poss_off), int(p["rank"]), r(p.rating_total, 2), int(p.rank_without),
                      r(p.rating_total_without, 2), int(p.rank_estimate), r(p.rating_off_estimate, 2),
                      r(p.rating_def_estimate, 2), r(p.rating_total_estimate, 2),
                      r(p.rating_total_estimate - p.rating_total, 2)])

    leaders = [["season", "today", "rating", "without height and weight", "rating", "with the estimate", "rating"]]
    for year, group in both.groupby("season"):
        row = [f"{year - 1}-{str(year)[-2:]}"]
        for suffix in ("", "_without", "_estimate"):
            best = group.loc[group[f"rating_total{suffix}"].idxmax()]
            row += [best.player_name, r(best[f"rating_total{suffix}"], 2)]
        leaders.append(row)

    panel = pd.read_parquet("outputs/season_panel.parquet", columns=["player_id", "season", "height_in", "weight_lb"])
    panel = panel.drop_duplicates(["player_id", "season"]).assign(height_in=lambda f: f.height_in.round())
    joined = both.merge(panel, on=keys, how="left")
    bands = [["end", "listed height", "era", "player-seasons", "move with the estimate, against today",
              "move without height and weight, against today"]]
    for end, poss, column in (("offense", "poss_off", "rating_off"), ("defense", "poss_def", "rating_def")):
        regulars = joined[joined[poss] >= 1000]
        for low, high, name in BANDS:
            band = regulars[(regulars.height_in >= low) & (regulars.height_in <= high)]
            for era, first, last in ERAS:
                part = band[(band.season >= first) & (band.season <= last)]
                bands.append([end, name, era, len(part), r((part[f"{column}_estimate"] - part[column]).mean()),
                              r((part[f"{column}_without"] - part[column]).mean())])

    named = [["group", "player", "listed height, inches", "listed weight, pounds", "offense move", "defense move",
              "total move", "total move without height and weight"]]
    now = joined[(joined.season == 2026) & (joined.poss_off >= 1000)]
    for group, frame in (("five tallest", now.nlargest(5, "height_in")), ("five shortest", now.nsmallest(5, "height_in")),
                         ("five heaviest", now.nlargest(5, "weight_lb")), ("five lightest", now.nsmallest(5, "weight_lb"))):
        for _, p in frame.iterrows():
            named.append([group, p.player_name, int(p.height_in), int(p.weight_lb),
                          r(p.rating_off_estimate - p.rating_off, 2), r(p.rating_def_estimate - p.rating_def, 2),
                          r(p.rating_total_estimate - p.rating_total, 2), r(p.rating_total_without - p.rating_total, 2)])
    return top20, leaders, bands, named


def main() -> int:
    within, rule = within_season()
    top20, leaders, bands, named = eye_check()
    tabs = {"Within-season": within, "The rule": rule, "Year over year": year_over_year(), "Top 20 2025-26": top20,
            "Top-rated each season": leaders, "Movers by height": bands, "Named movers 2025-26": named}
    json.dump(tabs, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
    for name, rows in tabs.items():
        print(name, len(rows), "rows,", len(rows[0]), "columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
