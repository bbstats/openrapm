"""Experiment 148's follow-up read (notes/DECISIONS.md, "A follow-up read, registered 10:02 PM"): why the box-score
prior leaves the two matchup inputs unused.  It builds no ratings.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/probe148.py capture 2022
        runs `openrapm rate` for one rated season under the side config, in this process, up to the moment the
        defensive booster would be fitted, and saves the training rows it was about to be handed
        (outputs/prior148/train_D_<season>.pkl: the rows, the input names, the booster settings, the era kernel).
        The offensive booster is not fitted: a stand-in answers 0 for it, and the run stops at the defensive one.
    .venv/Scripts/python scratch/2026-12-08_wing_defense/probe148.py read [SEASON ...]
        on each saved season's rows that hold the two inputs:
        1. the label less today's out-of-player prediction (18 inputs, five player folds, fitted on every training
           row) regressed on the two inputs together, each in standard deviations, weighted by the row weight,
           standard errors clustered by player
        2. the booster's out-of-player weighted squared error on those rows with 18 inputs and with 20, fitted on
           every training row and fitted on those rows alone, and the two inputs' share of gain in each 20-input fit
        Writes outputs/csv/probe148.csv.
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
SIDE_CONFIG = "A:/code/spmm/scratch/2026-12-08_wing_defense/config_prior148.yaml"
TARGET = "points_with_expected_opponent_threes_late_as_scored"
FEATURES = "hustle_no_three_pct_self_creation_matchup_defence"
INPUTS = ["attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"]
SHORT = dict(zip(INPUTS, ("harder cover", "turnovers forced")))
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


class Captured(Exception):
    pass


def capture(season: int) -> int:
    os.environ["OPENRAPM_CONFIG"] = SIDE_CONFIG
    os.environ["OPENRAPM_JOBS"] = "1"
    import openrapm.box_prior as bp
    from openrapm.commands.cli import main
    real_predict = bp.predict

    def fit(train, inputs, params, n_folds=5, fold_assignment=0, kernel=None, bags=0, prediction="folds",
            split_per_bag=False, bag_draw=0):
        if "defense" not in train.columns:
            return "stand-in"                       # the offensive booster: not fitted
        path = OUT / "prior148" / f"train_D_{season}.pkl"
        with open(path, "wb") as handle:
            pickle.dump({"season": season, "train": train, "inputs": list(inputs), "params": dict(params),
                         "n_folds": n_folds, "fold_assignment": fold_assignment, "kernel": kernel, "bags": bags,
                         "prediction": prediction}, handle)
        print(f"saved {path.name}: {len(train):,} rows, {len(inputs)} inputs", flush=True)
        raise Captured

    def predict(model, rows):
        return np.zeros(len(rows)) if isinstance(model, str) else real_predict(model, rows)

    bp.fit_prior, bp.predict = fit, predict
    try:
        main(["rate", "--setting", "test", "--defensive-target", TARGET, "--booster-params", "lgb1_tune2",
              "--features", FEATURES, "--early-columns=", "--seasons", str(season), "--name", "probe148"])
    except Captured:
        return 0
    print("the defensive booster was never reached")
    return 1


def out_of_player(bp, train: pd.DataFrame, inputs, saved: dict, kernel) -> tuple:
    """(each row's prediction from the fold booster that never saw its player, the booster fitted on every row)."""
    prior = bp.fit_out_of_player(train, inputs, saved["params"], saved["n_folds"], saved["fold_assignment"], kernel)
    matrix = train[inputs].to_numpy(float)
    players = train.index.to_numpy()
    answer = np.full(len(train), np.nan)
    for model, held in zip(prior.fold_models, prior.held_out_players):
        rows = np.isin(players, list(held))
        answer[rows] = model.predict(matrix[rows])
    assert np.isfinite(answer).all()
    return answer, prior.full


def clustered(design: np.ndarray, y: np.ndarray, weight: np.ndarray, cluster: np.ndarray) -> tuple:
    """Weighted least squares with standard errors clustered by `cluster`: (coefficients, standard errors)."""
    xtwx = design.T @ (design * weight[:, None])
    beta = np.linalg.solve(xtwx, design.T @ (weight * y))
    score = design * (weight * (y - design @ beta))[:, None]
    sums = pd.DataFrame(score).groupby(cluster).sum().to_numpy()
    bread = np.linalg.inv(xtwx)
    cov = bread @ (sums.T @ sums) @ bread
    return beta, np.sqrt(np.diag(cov))


def gain_share(model, inputs) -> dict:
    booster = getattr(model, "booster_", None) or model.model.booster_
    gain = pd.Series(booster.feature_importance(importance_type="gain"), index=list(inputs))
    return {name: float(gain[name] / gain.sum()) for name in INPUTS if name in gain.index}


def read(seasons) -> int:
    import openrapm.box_prior as bp
    rows = []
    for season in seasons:
        with open(OUT / "prior148" / f"train_D_{season}.pkl", "rb") as handle:
            saved = pickle.load(handle)
        train, twenty, kernel = saved["train"], saved["inputs"], saved["kernel"]
        eighteen = [name for name in twenty if name not in INPUTS]
        has = train[INPUTS].notna().all(axis=1).to_numpy()
        weight = train.row_weight.to_numpy(float)
        label = train.label.to_numpy(float)
        players = train.index.to_numpy()
        print(f"\n=== rated {season}: {len(train):,} training rows of {len(np.unique(players)):,} players, "
              f"{has.sum():,} rows of {len(np.unique(players[has])):,} players hold the two inputs; "
              f"{len(eighteen)} and {len(twenty)} inputs; bags {saved['bags']}, kernel "
              f"{'yes' if kernel is not None else 'no'} ===", flush=True)
        some = train[has]
        some_kernel = None if kernel is None else np.asarray(kernel)[has]
        fits = {}
        for where, frame, k in (("every row", train, kernel), ("rows with the inputs", some, some_kernel)):
            for label_, names in (("18 inputs", eighteen), ("20 inputs", twenty)):
                answer, full = out_of_player(bp, frame, names, saved, k)
                fits[(where, label_)] = (answer[has] if where == "every row" else answer, full)
        y, w, who = label[has], weight[has], players[has]
        # 1. the label less today's out-of-player prediction, on the two inputs
        residual = y - fits[("every row", "18 inputs")][0]
        values = some[INPUTS].to_numpy(float)
        mean = np.average(values, axis=0, weights=w)
        spread = np.sqrt(np.average((values - mean) ** 2, axis=0, weights=w))
        design = np.column_stack([np.ones(len(y)), (values - mean) / spread])
        beta, se = clustered(design, residual, w, who)
        record = {"rated season": season, "rows with the inputs": int(has.sum()), "players": len(np.unique(who)),
                  "label spread": float(np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w)))}
        for k, name in enumerate(INPUTS, 1):
            record[f"label slope, {SHORT[name]}"] = beta[k]
            record[f"standard error, {SHORT[name]}"] = se[k]
            record[f"in standard errors, {SHORT[name]}"] = beta[k] / se[k]
        # the same with each input alone
        for k, name in enumerate(INPUTS, 1):
            alone, alone_se = clustered(design[:, [0, k]], residual, w, who)
            record[f"alone, {SHORT[name]}"] = alone[1]
            record[f"alone in standard errors, {SHORT[name]}"] = alone[1] / alone_se[1]
        # added beside the registered form: the label on the prediction and the two inputs, so the prediction's
        # scale is free and an input cannot stand in for a prediction that is too narrow
        free, free_se = clustered(np.column_stack([design, fits[("every row", "18 inputs")][0]]), y, w, who)
        record["prediction's scale when free"] = free[3]
        for k, name in enumerate(INPUTS, 1):
            record[f"scale free, {SHORT[name]}"] = free[k]
            record[f"scale free in standard errors, {SHORT[name]}"] = free[k] / free_se[k]
        # added after the first numbers were read: the same with every one of the 18 inputs beside the prediction
        # as a straight line, so an input cannot stand in for height, steals or any other column the booster holds
        others = some[eighteen].to_numpy(float)
        filled = np.where(np.isfinite(others), others, np.nanmean(others, axis=0))
        beside = np.column_stack([design, fits[("every row", "18 inputs")][0], filled])
        beside = beside[:, np.r_[True, beside[:, 1:].std(axis=0) > 0]]
        full, full_se = clustered(beside, y, w, who)
        for k, name in enumerate(INPUTS, 1):
            record[f"beside every input, {SHORT[name]}"] = full[k]
            record[f"beside every input in standard errors, {SHORT[name]}"] = full[k] / full_se[k]
        # 2. the booster's out-of-player squared error on the same rows
        errors = {key: (y - answer) ** 2 for key, (answer, _) in fits.items()}
        for where in ("every row", "rows with the inputs"):
            base, new = errors[(where, "18 inputs")], errors[(where, "20 inputs")]
            record[f"squared error, 18 inputs, fitted on {where}"] = np.average(base, weights=w)
            diff = new - base
            gap, gap_se = clustered(np.ones((len(diff), 1)), diff, w, who)
            record[f"20 less 18, fitted on {where}"] = gap[0]
            record[f"20 less 18 in standard errors, fitted on {where}"] = gap[0] / gap_se[0]
            for name, share in gain_share(fits[(where, "20 inputs")][1], twenty).items():
                record[f"share of gain, {SHORT[name]}, fitted on {where}"] = share
        rows.append(record)
        print(pd.Series(record).round(4).to_string(), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "csv" / "probe148.csv", index=False)
    return 0


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "capture":
        return capture(int(sys.argv[2]))
    if len(sys.argv) >= 2 and sys.argv[1] == "read":
        seasons = [int(s) for s in sys.argv[2:]] or sorted(
            int(p.stem.rsplit("_", 1)[1]) for p in (OUT / "prior148").glob("train_D_*.pkl"))
        return read(seasons)
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
