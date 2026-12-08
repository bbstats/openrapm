"""Review probe 7 (C6): the within-player read of 12_within_player.py, fitted again from scratch (no code shared
with the study) and attacked: a trend of his own for every player, inside one team only, season-to-season changes,
next season's assignment beside this season's, and the cross-section among perimeter regulars."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
OUT = "outputs/wing_defense/"


def fe_fit(df: pd.DataFrame, y: str, xs: list, fes: list, trend: bool = False, w: str = "poss_def", cluster: str = "player_id"):
    n = len(df)
    blocks = [sp.csr_matrix((np.ones(n), (np.arange(n), pd.factorize(df[f])[0]))) for f in fes]
    if trend:
        codes = pd.factorize(df.player_id)[0]
        blocks.append(sp.csr_matrix((df.season.to_numpy(float) - 2022.0, (np.arange(n), codes))))
    dummies = sp.hstack(blocks).toarray()
    root = np.sqrt(df[w].to_numpy(float))

    def residual(a):
        coef, *_ = np.linalg.lstsq(dummies * root[:, None], a * (root[:, None] if a.ndim == 2 else root), rcond=None)
        return a - dummies @ coef
    x, target = residual(df[xs].to_numpy(float)), residual(df[y].to_numpy(float))
    weight = root ** 2
    xtx = (x * weight[:, None]).T @ x
    beta = np.linalg.solve(xtx, (x * weight[:, None]).T @ target)
    error = target - x @ beta
    scores = pd.DataFrame(x * (weight * error)[:, None]).groupby(pd.factorize(df[cluster])[0]).sum().to_numpy()
    groups = len(scores)
    cov = np.linalg.solve(xtx, scores.T @ scores) @ np.linalg.inv(xtx) * groups / (groups - 1)
    return beta, np.sqrt(np.diag(cov))


def show(label, df, y, xs, fes, **kw):
    beta, se = fe_fit(df, y, xs, fes, **kw)
    parts = "; ".join(f"{name} {b:+.3f} ({s:.3f}) t {b / s:+.2f}" for name, b, s in zip(xs, beta, se))
    print(f"  {label:58s} {y:26s} {parts}   [rows {len(df)}, players {df.player_id.nunique()}]")


ps = pd.read_parquet(OUT + "player_seasons.parquet")
reg = pd.read_parquet(OUT + "regulars.parquet")[["season", "player_id", "group"]]
t = ps[(ps.poss_def >= 500) & ps.top_share.notna()].merge(reg, on=["season", "player_id"], how="left")
t = t[t.groupby("player_id").season.transform("size") >= 2].copy()
perimeter = t[t.group.isin(["guards the small", "guards the middle"])].copy()
perimeter = perimeter[perimeter.groupby("player_id").season.transform("size") >= 1]
STEALS = ("steals_per100", "bad_pass_steals_per100", "lost_ball_steals_per100")
print(f"rows {len(t)}, players {t.player_id.nunique()}; perimeter rows {len(perimeter)}; the share's spread inside a player "
      f"{(t.top_share - t.groupby('player_id').top_share.transform('mean')).std():.3f}")
print("units: bad-pass steals mean %.3f sd %.3f; lost-ball steals mean %.3f sd %.3f; all steals mean %.3f sd %.3f" % (
    t.bad_pass_steals_per100.mean(), t.bad_pass_steals_per100.std(), t.lost_ball_steals_per100.mean(),
    t.lost_ball_steals_per100.std(), t.steals_per100.mean(), t.steals_per100.std()))
print("correlation of bad-pass + lost-ball with all steals:", round(np.corrcoef(t.bad_pass_steals_per100 + t.lost_ball_steals_per100, t.steals_per100)[0, 1], 3))

for who, part in (("perimeter", perimeter), ("everyone", t)):
    print(f"\n== {who}: coefficient of the top-creator share (times 0.10 for a share of 0.10 more)")
    for y in STEALS:
        show("as the study: a level per player and season", part, y, ["top_share"], ["player_id", "season"])
    part = part.assign(pass_minus_dribble=part.bad_pass_steals_per100 - part.lost_ball_steals_per100)
    show("pass steals minus dribbler steals", part, "pass_minus_dribble", ["top_share"], ["player_id", "season"])
    for y in STEALS:
        show("+ playing time, starts, height guarded", part, y, ["top_share", "team_possession_share", "games_started_share",
                                                               "height_guarded"], ["player_id", "season"])
    three = part[part.groupby("player_id").season.transform("size") >= 3]
    for y in STEALS:
        show("+ a trend of his own (3+ seasons)", three, y, ["top_share"], ["player_id", "season"], trend=True)
    spell = part.assign(spell=part.player_id.astype(str) + "_" + part.team_id.astype(str))
    spell = spell[spell.groupby("spell").season.transform("size") >= 2]
    for y in STEALS:
        show("inside one team only (a level per player-team)", spell, y, ["top_share"], ["spell", "season"])
    # season-to-season changes
    s = part.sort_values(["player_id", "season"])
    prev = s.groupby("player_id").shift(1)
    change = pd.DataFrame({"player_id": s.player_id, "season": s.season, "gap": s.season - prev.season,
                           "poss_def": np.minimum(s.poss_def, prev.poss_def), "d_share": s.top_share - prev.top_share,
                           **{f"d_{y}": s[y] - prev[y] for y in STEALS}}).dropna()
    change = change[change.gap == 1]
    for y in STEALS:
        show("season-to-season changes", change, f"d_{y}", ["d_share"], ["season"])
    # next season's share beside this season's: if the assignment follows the steals, the lead carries it
    nxt = s.groupby("player_id").shift(-1)
    lead = s.assign(next_share=nxt.top_share, next_gap=nxt.season - s.season)
    lead = lead[(lead.next_gap == 1)].dropna(subset=["next_share"])
    lead = lead[lead.groupby("player_id").season.transform("size") >= 2]
    for y in STEALS:
        show("this season's share and next season's", lead, y, ["top_share", "next_share"], ["player_id", "season"])
    # one season out at a time
    values = []
    for season in sorted(part.season.unique()):
        rest = part[part.season != season]
        rest = rest[rest.groupby("player_id").season.transform("size") >= 2]
        values.append(fe_fit(rest, "bad_pass_steals_per100", ["top_share"], ["player_id", "season"])[0][0])
    print(f"  bad-pass steals, one season out at a time: {min(values):+.3f} .. {max(values):+.3f}")

print("\n== the cross-section among perimeter regulars (the regulars table: 1,000+ defensive possessions)")
r = pd.read_parquet(OUT + "regulars.parquet")
r = r[r.group.isin(["guards the small", "guards the middle"]) & r.top_share.notna()].copy()
r["fifth"] = r.groupby("season").top_share.transform(lambda c: pd.qcut(c, 5, labels=False))
print(r.groupby("fifth").apply(lambda g: pd.Series({
    "players": len(g), "top share": np.average(g.top_share, weights=g.poss_def),
    "steals per 100": np.average(g.steals_per100, weights=g.poss_def),
    "bad-pass steals": np.average(g.bad_pass_steals_per100, weights=g.poss_def),
    "lost-ball steals": np.average(g.lost_ball_steals_per100, weights=g.poss_def),
    "started share": np.average(g.games_started_share, weights=g.poss_def),
    "playing time share": np.average(g.team_possession_share, weights=g.poss_def),
    "published defense": np.average(g.rating_def, weights=g.poss_def)}), include_groups=False).round(3).to_string())
for y in STEALS:
    show("across players: a level per season only", r, y, ["top_share"], ["season"])
    show("across players + playing time, starts, height guarded", r, y, ["top_share", "team_possession_share",
                                                                      "games_started_share", "height_guarded"], ["season"])
starters = r[r.games_started_share >= 0.8]
for y in STEALS:
    show("across players, starters only (80%+ of games started)", starters, y, ["top_share"], ["season"])
