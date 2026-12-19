"""Usage's creator model on held-back games: on an assisted make, did the passer or the shooter create it?

The model is src/openrapm/usage_creator.py.  Each season's games are dealt into four parts by game id; each part is
held back in turn while the three versions are fitted on the other three:
    passer    every assisted make created by the passer, x = 1
    shooter   every assisted make created by the shooter, x = 0
    both      either; x comes out of the fit
and each is scored on the held-back part by the log likelihood of what happened there: who ended each play, and on an
assisted make who passed.  Those facts do not depend on any split, so the versions compare fairly.  Then `both` is
fitted on the whole season for its x: over every assisted make, and per player as passer and as shooter.

    python scripts/checks/170_usage_creator.py build [SEASON ...]     writes outputs/usage_creator/, skips seasons done
    python scripts/checks/170_usage_creator.py read

Output: season_<season>.json (held-back log likelihood and plays per version, the season's x) and
players_<season>.parquet (both's x per player, fitted on the whole season).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from openrapm import usage_creator
from openrapm.data import usage_files

OUT = Path("outputs/usage_creator")
PARTS = 4
SEASONS = range(1997, 2028)
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))


def subset(data: dict, keep: np.ndarray) -> dict:
    return {key: value[keep] for key, value in data.items()}


def build_season(season: int) -> None:
    began = time.time()
    data = usage_creator.play_counts(usage_files.season_stints(season))
    games = np.unique(data["game_id"])
    part_of = {game: number % PARTS for number, game in enumerate(games)}
    part = np.array([part_of[game] for game in data["game_id"]])
    held = {version: dict(log_likelihood=0.0, plays=0.0) for version in usage_creator.VERSIONS}
    for k in range(PARTS):
        train, test = subset(data, part != k), subset(data, part == k)
        for version in usage_creator.VERSIONS:
            scored = usage_creator.score(usage_creator.fit(train, version), test)
            held[version]["log_likelihood"] += scored["log_likelihood"]
            held[version]["plays"] += scored["plays"]
    whole = usage_creator.fit(data, "both")
    shares = usage_creator.passer_shares(whole, data)
    names = usage_files.player_teams(season).set_index("player_id")[["firstName", "familyName"]]
    players = shares["players"].join(names, on="player_id").join(whole["players"], on="player_id")
    players.to_parquet(OUT / f"players_{season}.parquet", index=False)
    record = dict(season=season, held=held, x=shares["x"], league=whole["league"],
                  assisted_makes=float(data["pairs"].sum()), plays=float(data["alone"].sum() + data["pairs"].sum()),
                  seconds=time.time() - began)
    (OUT / f"season_{season}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    per = {v: held[v]["log_likelihood"] / held[v]["plays"] for v in held}
    print(f"{season}: held-back log likelihood per play, passer {per['passer']:.5f}, shooter {per['shooter']:.5f}, "
          f"both {per['both']:.5f}; x {shares['x']:.3f} ({time.time() - began:.0f}s)", flush=True)


def build(seasons) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for season in seasons:
        if (OUT / f"season_{season}.json").exists():
            continue
        build_season(season)
    return 0


def spread(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def read() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for path in sorted(OUT.glob("season_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        held = record["held"]
        per = {v: held[v]["log_likelihood"] / held[v]["plays"] for v in held}
        rows.append(dict(season=record["season"], x=record["x"], plays=record["plays"],
                         both_vs_passer=1000 * (per["both"] - per["passer"]),
                         both_vs_shooter=1000 * (per["both"] - per["shooter"]),
                         passer_vs_shooter=1000 * (per["passer"] - per["shooter"])))
    table = pd.DataFrame(rows).set_index("season")
    pd.set_option("display.width", 200)
    print("held-back log likelihood per play, thousandths, above 0: the first version predicts better")
    print(table.round(3).to_string())
    print()
    for era, first, last in ERAS:
        part = table[(table.index >= first) & (table.index <= last)]
        cells = []
        for column in ("both_vs_passer", "both_vs_shooter", "passer_vs_shooter"):
            mean, se = part[column].mean(), spread(part[column])
            cells.append(f"{column} {mean:+.3f} z {mean / se:+.1f} better {int((part[column] > 0).sum())}/{len(part)}")
        print(f"{era}: x {part.x.mean():.3f}; " + "; ".join(cells))
    return 0


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "read"
    chosen = [int(s) for s in sys.argv[2:]] or list(SEASONS)
    sys.exit(build(chosen) if command == "build" else read())
