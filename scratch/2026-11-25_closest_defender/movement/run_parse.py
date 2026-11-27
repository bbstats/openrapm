"""Parse every movement archive once; one worker takes every `nw`-th archive; results saved per game as it goes.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/run_parse.py <worker> <n_workers>
    .venv/Scripts/python scratch/2026-11-25_closest_defender/movement/run_parse.py test <json path>
"""
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvparse import parse_game, unpack  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ARC = Path("A:/code/spmm/data/tracking/movement_7z")
TMP = Path("A:/code/spmm/data/tracking/movement_tmp")


def save(gid, rows, pairs, roster, info, stem):
    for name, d in (("shots", rows), ("pairs", pairs), ("roster", roster)):
        (OUT / name).mkdir(parents=True, exist_ok=True)
        if len(d):
            d.to_parquet(OUT / name / f"{gid}.parquet", index=False)
    (OUT / "info").mkdir(parents=True, exist_ok=True)
    (OUT / "info" / f"{stem}.json").write_text(json.dumps(info), encoding="utf-8")


def main():
    inp = pd.read_parquet(HERE / "inputs_2016.parquet")
    by_game = {g: d for g, d in inp.groupby("game_id")}
    if sys.argv[1] == "test":
        t = time.time()
        js = sys.argv[2]
        gid = json.load(open(js, encoding="utf-8"))["gameid"]
        res = parse_game(js, by_game[gid])
        print(time.time() - t, "s")
        gid, rows, pairs, roster, info = res
        print(info, len(rows), "of", len(by_game[gid]))
        pd.set_option("display.width", 250, "display.max_columns", 100)
        print(rows.head(3).T)
        print(rows.describe().T[["mean", "50%"]])
        print(pairs[pairs.rule == "B"].sort_values("secs", ascending=False).head(15))
        rows.to_parquet(HERE / "test_rows.parquet")
        pairs.to_parquet(HERE / "test_pairs.parquet")
        return
    wk, nw = int(sys.argv[1]), int(sys.argv[2])
    arcs = sorted(p for p in ARC.glob("*.7z"))[wk::nw]
    tmp = TMP / f"w{wk}"
    t0 = time.time()
    for k, a in enumerate(arcs):
        if (OUT / "info" / f"{a.stem}.json").exists():
            continue
        js = unpack(a, tmp)
        if js is None:
            save("none", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), dict(archive=a.name, empty=True), a.stem)
            continue
        try:
            with open(js, encoding="utf-8") as fh:  # the game id is in the file's first bytes
                head = fh.read(200)
            gid = head.split('"gameid":"')[1].split('"')[0] if '"gameid":"' in head else None
            shots = by_game.get(gid)
            if shots is None:
                save("none", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                     dict(archive=a.name, gameid=gid, no_shots=True), a.stem)
                continue
            gid, rows, pairs, roster, info = parse_game(js, shots)
            info.update(archive=a.name, attempts=len(shots), found=len(rows))
            save(gid, rows, pairs, roster, info, a.stem)
            print(f"{k + 1}/{len(arcs)} {a.name} {gid} {len(rows)}/{len(shots)} {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {a.name}: {e!r}", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("WORKER DONE", wk, flush=True)


if __name__ == "__main__":
    main()
