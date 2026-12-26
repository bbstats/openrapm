"""The second prior's files on disk: the normal equations its line is fitted on, one file per season.

`openrapm second-prior --tag TAG` writes them under outputs/second_prior/<TAG>/ (paths.outputs); `openrapm rate
--second-prior TAG` and `openrapm folds` read them back (second_prior.py, the line).

    grams_<season>.npz        per side ("offense", "defense"): G, b, G_fold, b_fold and n of swap_adjust.PairGrams,
                              summed over the season's within-season folds
    inputs_<season>.parquet   every fold player's inputs: season, repeat, fold, side, player_id and
                              second_prior.INPUTS
    run.json                  the command that wrote them and the folds and boosters it read

A line fitted on the rating (rating_line.py, `openrapm second-prior --target rating`) has sums_<season>.npz in place of
the grams: Q, c, yy and sw of rating_line.RatingSums, both ends in one file.  A line of more than LARGE columns (the
products of two inputs, experiment 152, 3,782) keeps Q beside it as sums_<season>_Q.npy, which is read off the disk as
it is used: thirty seasons of it are 3.4 GB.

Example: outputs/second_prior/ctx81/grams_2019.npz holds 2019's share of both lines, from its twelve folds.

The early columns' files (early_columns.py; `openrapm early-columns --tag TAG`) are under outputs/early_columns/<TAG>/:

    sums_<folds>_<season>.npz   one season-so-far fold's rating_line.RatingSums over each end's line inputs and its
                                missed-games gap, with `share`, the share of the season the fold was rated from;
                                <folds> is the fold set's tag under outputs/within/
    run.json                    the line they stand beside, the fold sets and boosters read, the inputs in order

A large Q (beside a line of the products of two inputs) is a file of its own here too, sums_<folds>_<season>_Q.npy:
ninety of them are 10 GB on the disk, read one at a time.

Example: outputs/early_columns/poly152_so_far/sums_est151a_cut25_held_2019.npz is 2019 rated from its first quarter.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..rating_line import FITTED_PARTS, RatingSums
from ..swap_adjust import PairGrams
from .config import resolve

__all__ = ["SIDES", "grams_directory", "grams_path", "write_grams", "read_grams", "rating_sums_path",
           "write_rating_sums", "read_rating_sums", "load_grams", "write_run", "read_run", "line_setup",
           "early_directory", "early_sums_path", "write_early_sums", "load_early_sums"]

SIDES = ("offense", "defense")
LARGE = 1000                     # columns above which a season's Q is a file of its own
FIELDS = ("G", "b", "G_fold", "b_fold", "n")


def grams_directory(cfg: dict, tag: str) -> Path:
    """outputs/second_prior/<tag>/."""
    return resolve(cfg, "outputs") / "second_prior" / tag


def grams_path(directory: Path, season: int) -> Path:
    return Path(directory) / f"grams_{int(season)}.npz"


def write_grams(path: Path, grams: dict) -> None:
    """One season's {side: PairGrams} to `path`."""
    np.savez(path, **{f"{side}_{field}": np.asarray(getattr(grams[side], field)) for side in SIDES
                      for field in FIELDS})


def read_grams(path: Path) -> dict:
    """{side: PairGrams} from one season's file."""
    stored = np.load(path)
    return {side: PairGrams(G=stored[f"{side}_G"], b=stored[f"{side}_b"], G_fold=stored[f"{side}_G_fold"],
                            b_fold=stored[f"{side}_b_fold"], n=int(stored[f"{side}_n"])) for side in SIDES}


def rating_sums_path(directory: Path, season: int) -> Path:
    return Path(directory) / f"sums_{int(season)}.npz"


def write_rating_sums(path: Path, sums: RatingSums) -> None:
    """One season's `RatingSums` to `path`, a large Q beside it."""
    if len(sums.c) > LARGE:
        np.save(_large_path(path), np.asarray(sums.Q, dtype=float))
        np.savez(path, c=sums.c, yy=sums.yy, sw=sums.sw)
        return
    np.savez(path, Q=sums.Q, c=sums.c, yy=sums.yy, sw=sums.sw)


def read_rating_sums(path: Path) -> RatingSums:
    """One season's `RatingSums` from `path`; a large Q stays on the disk until it is used."""
    stored = np.load(path)
    Q = stored["Q"] if "Q" in stored.files else np.load(_large_path(path), mmap_mode="r")
    return RatingSums(Q=Q, c=stored["c"], yy=float(stored["yy"]), sw=float(stored["sw"]))


def _large_path(path: Path) -> Path:
    return Path(path).with_name(f"{Path(path).stem}_Q.npy")


def load_grams(cfg: dict, tag: str, padded: bool | None = True) -> dict:
    """{season: {side: PairGrams}} for every season under outputs/second_prior/<tag>/, or {season: RatingSums} for a
    line fitted on the rating; stops, naming the command that writes them, when there are none, and when run.json does
    not say the context numbers were padded as `padded` asks (None: either), so a line is never applied to inputs of
    another kind than it was fitted on."""
    directory = grams_directory(cfg, tag)
    paths = sorted(directory.glob("grams_*.npz"))
    rating_paths = sorted(directory.glob("sums_*.npz"))
    if not paths and not rating_paths:
        raise SystemExit(f"no second-prior grams in {directory}: `openrapm second-prior --tag {tag}` writes them")
    if padded is not None and bool(read_run(directory).get("padded", False)) != padded:
        raise SystemExit(f"{directory}/run.json does not say padded={padded}: these grams were fitted on context "
                         "numbers of another kind; write them again with `openrapm second-prior`")
    if rating_paths:
        return {int(path.stem.removeprefix("sums_")): read_rating_sums(path) for path in rating_paths}
    return {int(path.stem.removeprefix("grams_")): read_grams(path) for path in paths}


def write_run(directory: Path, record: dict) -> None:
    (Path(directory) / "run.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def line_setup(cfg: dict, tag: str, inputs: list) -> dict:
    """run.json of outputs/second_prior/<tag>/, after checking its line read `inputs` in that order (a line applied
    to other inputs than it was fitted on would read each weight on the wrong number) and that its normal equations
    hold one row per input; it carries `type_scale` when the line reads step 5's numbers.

    The second check catches grams written under a set's name without all of its inputs: until 2026-10-22
    `openrapm second-prior --inputs context_and_types_centred` wrote 9-input grams under 29 names."""
    directory = grams_directory(cfg, tag)
    record = read_run(directory)
    if list(record.get("inputs", [])) != list(inputs):
        raise SystemExit(f"outputs/second_prior/{tag} was fitted on the inputs {record.get('inputs')}, not {inputs}")
    rating_paths = sorted(directory.glob("sums_*.npz"))
    if rating_paths:
        size = (len(np.load(rating_paths[0])["c"]) - FITTED_PARTS) // 2
        if size != len(inputs):
            raise SystemExit(f"outputs/second_prior/{tag} holds sums on {size} inputs a side where its run.json names "
                             f"{len(inputs)}; write them again with `openrapm second-prior`")
    paths = sorted(directory.glob("grams_*.npz"))
    if paths:
        size = int(np.load(paths[0])["offense_G"].shape[0])
        if size != len(inputs):
            raise SystemExit(f"outputs/second_prior/{tag} holds normal equations on {size} inputs where its run.json "
                             f"names {len(inputs)}; write them again with `openrapm second-prior`")
    return record


def read_run(directory: Path) -> dict:
    path = Path(directory) / "run.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def early_directory(cfg: dict, tag: str) -> Path:
    """outputs/early_columns/<tag>/."""
    return resolve(cfg, "outputs") / "early_columns" / tag


def early_sums_path(directory: Path, folds_tag: str, season: int) -> Path:
    return Path(directory) / f"sums_{folds_tag}_{int(season)}.npz"


def write_early_sums(path: Path, sums: RatingSums, share: float) -> None:
    """One season-so-far fold's `RatingSums` and the share of the season it was rated from, to `path`, a large Q beside
    it."""
    if len(sums.c) > LARGE:
        np.save(_large_path(path), np.asarray(sums.Q, dtype=float))
        np.savez(path, c=sums.c, yy=sums.yy, sw=sums.sw, share=float(share))
        return
    np.savez(path, Q=sums.Q, c=sums.c, yy=sums.yy, sw=sums.sw, share=float(share))


def load_early_sums(cfg: dict, tag: str, inputs: list) -> dict:
    """{season: [(share, RatingSums), ...]} from outputs/early_columns/<tag>/, a season's fold sets in the order
    run.json names them; stops when there are none, when they were written for other inputs than `inputs`, the line's
    in order, or when a file does not hold one column per input and one for the gap on each end.  A large Q stays on the
    disk until it is used."""
    directory = early_directory(cfg, tag)
    record = read_run(directory)
    if not record:
        raise SystemExit(f"no early-column sums in {directory}: `openrapm early-columns --tag {tag}` writes them")
    if list(record.get("inputs", [])) != list(inputs):
        raise SystemExit(f"outputs/early_columns/{tag} was written for the inputs {record.get('inputs')}, not {inputs}")
    size = FITTED_PARTS + 2 * (len(inputs) + 1)
    out = {}
    for folds_tag in record["folds"]:
        for season in record["seasons"]:
            path = early_sums_path(directory, folds_tag, season)
            if not path.exists():
                raise SystemExit(f"{path} is missing: `openrapm early-columns --tag {tag}` stopped before it")
            sums = read_rating_sums(path)
            if len(sums.c) != size or sums.Q.shape != (size, size):
                raise SystemExit(f"{path} holds {len(sums.c)} columns where {size} are expected: two fitted "
                                 f"parts, and {len(inputs)} inputs and the gap on each end")
            out.setdefault(int(season), []).append((float(np.load(path)["share"]), sums))
    return out
