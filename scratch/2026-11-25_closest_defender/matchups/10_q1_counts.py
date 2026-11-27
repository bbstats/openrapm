"""Question 1: what the per-game matchup pair counts record (2026-27, every game with all tables).

Sum checks per attacker-game and per defender-game against the box score and the play-by-play; the blocked-shot
test and the shooting-foul test (is the play-by-play's blocker / fouler the pair's defender, as a matchup block or
a help block); how often the blocker / fouler is the defender with the most matchup time on that shooter.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
sys.stdout.reconfigure(encoding="utf-8")
from common import OUT, box, fg_attempts, games, pairs, se_prop, shooting_fouls  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
m = pairs()
b = box()
shots = fg_attempts()
sf = shooting_fouls()
print("games", len(games()), "pairs", len(m), "shots", len(shots), "shooting fouls", len(sf))
print("integer-valued counts:", {c: bool((m[c] == m[c].round()).all()) for c in
      ["matchupFieldGoalsAttempted", "matchupBlocks", "shootingFouls", "helpFieldGoalsAttempted",
       "matchupFreeThrowsAttempted", "partialPossessions", "sec"]})

# ---- attacker-game sums
cols = dict(fga="matchupFieldGoalsAttempted", fgm="matchupFieldGoalsMade", fg3a="matchupThreePointersAttempted",
            fg3m="matchupThreePointersMade", fta="matchupFreeThrowsAttempted", ftm="matchupFreeThrowsMade",
            hfga="helpFieldGoalsAttempted", hfgm="helpFieldGoalsMade", hblk="helpBlocks", mblk="matchupBlocks",
            sfl="shootingFouls", pts="playerPoints", sec="sec", poss="partialPossessions")
att = m.groupby(["game_id", "off"]).agg(**{k: (v, "sum") for k, v in cols.items()}).reset_index()
bb = b[["game_id", "pid", "fieldGoalsAttempted", "fieldGoalsMade", "threePointersAttempted", "threePointersMade",
        "freeThrowsAttempted", "freeThrowsMade", "blocks", "points", "minutes"]]
att = att.merge(bb, left_on=["game_id", "off"], right_on=["game_id", "pid"], how="outer", indicator=True)
print(att._merge.value_counts())
a = att[att._merge == "both"].copy()
played = a[(a.fieldGoalsAttempted > 0) | (a.fga > 0) | (a.freeThrowsAttempted > 0)]
rows = []
for mine, theirs in [("fga", "fieldGoalsAttempted"), ("fgm", "fieldGoalsMade"), ("fg3a", "threePointersAttempted"),
                     ("fg3m", "threePointersMade"), ("fta", "freeThrowsAttempted"), ("ftm", "freeThrowsMade"),
                     ("pts", "points")]:
    d = played[mine] - played[theirs]
    rows.append(dict(stat=mine, attacker_games=len(played), box_total=int(played[theirs].sum()),
                     pairs_total=float(played[mine].sum()), share_exact=(d == 0).mean(),
                     share_pairs_short=(d < 0).mean(), share_pairs_over=(d > 0).mean(),
                     pairs_over_box=played[mine].sum() / played[theirs].sum()))
t1 = pd.DataFrame(rows)
print("\nATTACKER-GAME SUMS (matchup pairs vs box score)")
print(t1.to_string(index=False))
# help shots: are they a subset of matchup shots or extra?
print("help FGA total", a.hfga.sum(), "matchup FGA total", a.fga.sum(), "box FGA", a.fieldGoalsAttempted.sum())
print("(matchup FGA + help FGA) / box FGA", (a.fga.sum() + a.hfga.sum()) / a.fieldGoalsAttempted.sum())
# distribution of the gap
gap = played.fga - played.fieldGoalsAttempted
print("FGA gap distribution (pairs - box):")
print(gap.value_counts().sort_index().to_string())
t1.to_csv(OUT / "q1_attacker_sums.csv", index=False)

# ---- defender-game sums: blocks (matchup + help) vs box blocks; shooting fouls vs play-by-play
dfn = m.groupby(["game_id", "dfn"]).agg(mblk=("matchupBlocks", "sum"), hblk=("helpBlocks", "sum"),
                                         sfl=("shootingFouls", "sum"), fga=("matchupFieldGoalsAttempted", "sum"),
                                         hfga=("helpFieldGoalsAttempted", "sum"), sec=("sec", "sum")).reset_index()
dfn = dfn.merge(b[["game_id", "pid", "blocks", "foulsPersonal"]], left_on=["game_id", "dfn"],
                right_on=["game_id", "pid"], how="left")
pbp_blk = shots[shots.blocker > 0].groupby(["game_id", "blocker"]).size().rename("pbp_blk").reset_index()
pbp_sf = sf.groupby(["game_id", "fouler"]).size().rename("pbp_sf").reset_index()
dfn = dfn.merge(pbp_blk, left_on=["game_id", "dfn"], right_on=["game_id", "blocker"], how="left")
dfn = dfn.merge(pbp_sf, left_on=["game_id", "dfn"], right_on=["game_id", "fouler"], how="left")
dfn = dfn.fillna({"pbp_blk": 0, "pbp_sf": 0, "blocks": 0})
rows = []
for name, mine, theirs in [("blocks: matchup only", dfn.mblk, dfn.blocks), ("blocks: matchup + help",
                           dfn.mblk + dfn.hblk, dfn.blocks), ("shooting fouls vs pbp", dfn.sfl, dfn.pbp_sf)]:
    d = mine - theirs
    rows.append(dict(stat=name, defender_games=len(dfn), other_total=float(theirs.sum()), pairs_total=float(mine.sum()),
                     share_exact=(d == 0).mean(), share_short=(d < 0).mean(), share_over=(d > 0).mean()))
t2 = pd.DataFrame(rows)
print("\nDEFENDER-GAME SUMS")
print(t2.to_string(index=False))
t2.to_csv(OUT / "q1_defender_sums.csv", index=False)
print("box blocks vs play-by-play blocks, defender-games equal:", (dfn.blocks == dfn.pbp_blk).mean())

# ---- blocked-shot test
sh = m.set_index(["game_id", "off", "dfn"])
tot_sec = m.groupby(["game_id", "off"]).sec.sum()
top = m.sort_values("sec", ascending=False).drop_duplicates(["game_id", "off"]).set_index(["game_id", "off"]).dfn
rank = m.assign(r=m.groupby(["game_id", "off"]).sec.rank(ascending=False, method="first")).set_index(
    ["game_id", "off", "dfn"]).r


def pair_read(frame, who):
    """Per (game, shooter, defender) event counts against the pair's counts."""
    ev = frame.groupby(["game_id", "shooter", who]).size().rename("events").reset_index()
    ev = ev.rename(columns={who: "dfn", "shooter": "off"})
    key = pd.MultiIndex.from_frame(ev[["game_id", "off", "dfn"]])
    present = key.isin(sh.index)
    ev["pair_exists"] = present
    for c in ["matchupBlocks", "helpBlocks", "shootingFouls", "matchupFieldGoalsAttempted", "helpFieldGoalsAttempted",
              "sec", "matchupFreeThrowsAttempted"]:
        ev[c] = sh[c].reindex(key).fillna(0).to_numpy()
    k2 = pd.MultiIndex.from_frame(ev[["game_id", "off"]])
    ev["time_share"] = ev.sec / tot_sec.reindex(k2).to_numpy()
    ev["is_top"] = top.reindex(k2).to_numpy() == ev.dfn.to_numpy()
    ev["rank"] = rank.reindex(key).to_numpy()
    return ev


blocked = shots[shots.blocker > 0]
ev = pair_read(blocked, "blocker")
n = ev.events.sum()
print(f"\nBLOCKED-SHOT TEST: {n} blocks in {len(ev)} (game, shooter, blocker) groups")
out = {}
out["pair row exists"] = ev.loc[ev.pair_exists, "events"].sum() / n
out["pair matchupBlocks >= events"] = ev.loc[ev.matchupBlocks >= ev.events, "events"].sum() / n
out["pair helpBlocks >= events"] = ev.loc[ev.helpBlocks >= ev.events, "events"].sum() / n
out["pair matchup+help blocks >= events"] = ev.loc[ev.matchupBlocks + ev.helpBlocks >= ev.events, "events"].sum() / n
out["blocks recorded as matchup (sum)"] = ev.matchupBlocks.clip(upper=ev.events).sum() / n
out["blocks recorded as help (sum)"] = ev.helpBlocks.clip(upper=ev.events).sum() / n
out["blocker is top-time defender on shooter"] = ev.loc[ev.is_top, "events"].sum() / n
for k, v in out.items():
    print(f"  {k:45s} {v:.3f}  se {se_prop(v, n):.3f}")
print("  blocker's time share on the shooter, block-weighted: mean %.3f, median %.3f" %
      (np.average(ev.time_share, weights=ev.events), ev.loc[ev.index.repeat(ev.events)].time_share.median()))
print("  blocker's rank among the shooter's defenders by time:")
print((ev.groupby(ev["rank"].fillna(99).clip(upper=6)).events.sum() / n).round(3).to_string())
# matchup blocks vs help blocks split by time share
ev["kind"] = np.where(ev.matchupBlocks >= ev.events, "matchup", np.where(ev.helpBlocks >= ev.events, "help",
                      np.where(ev.matchupBlocks + ev.helpBlocks >= ev.events, "mixed", "missing")))
print(ev.groupby("kind").agg(blocks=("events", "sum"), mean_share=("time_share", "mean"),
                             top=("is_top", "mean")).to_string())
ev.to_csv(OUT / "q1_block_pairs.csv", index=False)
q1b = dict(out, n_blocks=int(n))

# ---- shooting-foul test
sfo = sf[sf.shooter > 0]
print(f"\nSHOOTING FOULS: {len(sf)} in pbp, {len(sfo)} with a fouled shooter found; and-ones {sfo.and_one.sum()}")
ev2 = pair_read(sfo, "fouler")
n2 = ev2.events.sum()
out2 = {}
out2["pair row exists"] = ev2.loc[ev2.pair_exists, "events"].sum() / n2
out2["pair shootingFouls >= events"] = ev2.loc[ev2.shootingFouls >= ev2.events, "events"].sum() / n2
out2["fouls recorded on pair (sum)"] = ev2.shootingFouls.clip(upper=ev2.events).sum() / n2
out2["fouler is top-time defender on shooter"] = ev2.loc[ev2.is_top, "events"].sum() / n2
for k, v in out2.items():
    print(f"  {k:45s} {v:.3f}  se {se_prop(v, n2):.3f}")
print("  fouler's time share on the shooter, foul-weighted: mean %.3f" % np.average(ev2.time_share,
                                                                                    weights=ev2.events))
print((ev2.groupby(ev2["rank"].fillna(99).clip(upper=6)).events.sum() / n2).round(3).to_string())
# split and-one vs not
for flag, part in sfo.groupby("and_one"):
    e = pair_read(part, "fouler")
    nn = e.events.sum()
    print(f"  and_one={flag}: n {nn}, on pair {e.shootingFouls.clip(upper=e.events).sum() / nn:.3f}, "
          f"top-time {e.loc[e.is_top, 'events'].sum() / nn:.3f}")
ev2.to_csv(OUT / "q1_foul_pairs.csv", index=False)

# shooting fouls in the pairs with no pbp foul by that defender on that shooter
allsf = m[m.shootingFouls > 0][["game_id", "off", "dfn", "shootingFouls"]]
pb = sfo.groupby(["game_id", "shooter", "fouler"]).size().rename("pbp").reset_index().rename(
    columns={"shooter": "off", "fouler": "dfn"})
j = allsf.merge(pb, on=["game_id", "off", "dfn"], how="left").fillna({"pbp": 0})
print("pair shooting fouls with a matching pbp foul (same shooter and fouler):",
      j.shootingFouls.clip(upper=j.pbp).sum() / j.shootingFouls.sum(), "of", j.shootingFouls.sum())

# ---- is a blocked shot charged to the blocker's pair as a matchup FGA?
ev["fga_ge_events"] = ev.matchupFieldGoalsAttempted >= ev.events
print("\nblocked shots where the blocker's pair has matchup FGA >= blocks:",
      ev.loc[ev.fga_ge_events, "events"].sum() / n, "; help FGA >= blocks:",
      ev.loc[ev.helpFieldGoalsAttempted >= ev.events, "events"].sum() / n)
pd.Series(q1b).to_csv(OUT / "q1_block_summary.csv")
