"""Question 1 follow-ups: is the blocked shot itself charged to the blocker's pair; where the missing attempts are;
do short-time pairs carry more than their share of shots (a sign of 'defender on the shot')."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, box, fg_attempts, floor, games, pairs, se_prop  # noqa: E402

m = pairs()
b = box()
shots = fg_attempts()
f = floor()
f = f[f.game_id.isin(games())]
print("heave rows", (f.action_type == "Heave").sum(), "; heave descriptions:",
      f[f.action_type == "Heave"].description.head(3).tolist())
print("field-goal rows in pbp", len(shots), "box FGA", b.fieldGoalsAttempted.sum())

# blocked shot charged to blocker's pair as a missed attempt?
m["miss"] = m.matchupFieldGoalsAttempted - m.matchupFieldGoalsMade
blk = shots[shots.blocker > 0].groupby(["game_id", "shooter", "blocker"]).size().rename("blocks").reset_index()
blk = blk.merge(m[["game_id", "off", "dfn", "miss", "matchupFieldGoalsAttempted", "sec"]],
                left_on=["game_id", "shooter", "blocker"], right_on=["game_id", "off", "dfn"], how="left").fillna(0)
n = blk.blocks.sum()
lo = np.minimum(blk.blocks, blk["miss"]).sum() / n
print(f"blocked shots: lower bound on the share charged to the blocker's pair as a miss {lo:.3f} (n {n})")
# what would chance give? for each block group, the shooter's game misses spread by time share
tot = m.groupby(["game_id", "off"]).agg(miss_tot=("miss", "sum"), sec_tot=("sec", "sum")).reset_index()
blk = blk.merge(tot, left_on=["game_id", "shooter"], right_on=["game_id", "off"], how="left", suffixes=("", "_t"))
blk["share_time"] = blk.sec / blk.sec_tot
blk["share_miss"] = blk["miss"] / blk.miss_tot
print("block-weighted mean: blocker's share of the shooter's time %.3f, of his charged misses %.3f" %
      (np.average(blk.share_time, weights=blk.blocks), np.average(blk.share_miss.fillna(0), weights=blk.blocks)))

# attempts by pair time-share: do short-time pairs carry more than their share of shots?
g = m.groupby(["game_id", "off"])
m["tshare"] = m.sec / g.sec.transform("sum")
m["fshare"] = m.matchupFieldGoalsAttempted / g.matchupFieldGoalsAttempted.transform("sum")
mm = m[g.matchupFieldGoalsAttempted.transform("sum") >= 5]
mm = mm.assign(bin=pd.cut(mm.tshare, [0, .02, .05, .1, .2, .3, .5, 1.0]))
t = mm.groupby("bin", observed=True).agg(pairs=("sec", "size"), time=("sec", "sum"),
                                         fga=("matchupFieldGoalsAttempted", "sum"),
                                         fg2a=("fg2a", "sum"), fg3a=("fg3a", "sum"), blk=("matchupBlocks", "sum"),
                                         sfl=("shootingFouls", "sum"))
for c in ["time", "fga", "fg2a", "fg3a", "blk", "sfl"]:
    t[c + "_pct"] = t[c] / t[c].sum()
t["fga_per_time_index"] = t.fga_pct / t.time_pct
t["fg2a_index"] = t.fg2a_pct / t.time_pct
t["fg3a_index"] = t.fg3a_pct / t.time_pct
t["blk_index"] = t.blk_pct / t.time_pct
t["sfl_index"] = t.sfl_pct / t.time_pct
print("\nATTEMPTS, BLOCKS, FOULS BY THE PAIR'S SHARE OF THE SHOOTER'S MATCHUP TIME (shooter-games with 5+ FGA)")
print(t[["pairs", "time_pct", "fga_index", "fg2a_index", "fg3a_index", "blk_index", "sfl_index"]
        ].round(3).to_string() if "fga_index" in t else
      t[["pairs", "time_pct", "fga_per_time_index", "fg2a_index", "fg3a_index", "blk_index", "sfl_index"]
        ].round(3).to_string())
t.to_csv(OUT / "q1_by_time_share.csv")

# where are the missing attempts? shooter-games short against the box
att = m.groupby(["game_id", "off"]).agg(fga=("matchupFieldGoalsAttempted", "sum"), npairs=("dfn", "size"),
                                         sec=("sec", "sum")).reset_index()
att = att.merge(b[["game_id", "pid", "fieldGoalsAttempted", "minutes"]], left_on=["game_id", "off"],
                right_on=["game_id", "pid"])
att["gap"] = att.fga - att.fieldGoalsAttempted
big = att[att.gap <= -5]
print("\nshooter-games short 5+ attempts:", len(big), "in games", big.game_id.nunique())
print(big[["game_id", "off", "fga", "fieldGoalsAttempted", "sec", "minutes"]].to_string(index=False))
# per game: share of attempts present
pg = att.groupby("game_id").agg(fga=("fga", "sum"), box=("fieldGoalsAttempted", "sum"))
pg["share"] = pg.fga / pg.box
print("games with under 90% of attempts in pairs:", (pg.share < 0.9).sum(), "of", len(pg))
print(pg.sort_values("share").head(8).to_string())
# the shots missing in games that are otherwise complete: by shot type
sh = shots.copy()
sh["bucket"] = np.where(sh.shot_value == 3, "three", np.where(sh.shot_dist <= 6, "0-6 ft",
                        np.where(sh.shot_dist <= 10, "6-10 ft", "11+ ft two")))
ok_games = pg.index[pg.share >= 0.9]
# per shooter-game short by exactly 1: what do his shots look like (blocked share, three share)
one = att[(att.gap == -1) & att.game_id.isin(ok_games)]
s1 = sh.merge(one[["game_id", "off"]], left_on=["game_id", "shooter"], right_on=["game_id", "off"])
s0 = sh.merge(att[(att.gap == 0) & att.game_id.isin(ok_games)][["game_id", "off"]],
              left_on=["game_id", "shooter"], right_on=["game_id", "off"])
print("\nshooter-games short by one vs exact: blocked share %.3f vs %.3f; three share %.3f vs %.3f; "
      "made share %.3f vs %.3f" % ((s1.blocker > 0).mean(), (s0.blocker > 0).mean(), (s1.shot_value == 3).mean(),
                                   (s0.shot_value == 3).mean(), s1.made.mean(), s0.made.mean()))
pg.to_csv(OUT / "q1_game_coverage.csv")
