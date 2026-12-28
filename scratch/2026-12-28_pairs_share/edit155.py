"""Experiment 155's setting put into the package, each replacement checked to occur exactly once."""
from pathlib import Path

EDITS = {
    "src/openrapm/rating_line.py": [
        ('''    Example: penalty 3.2 on 3,660 products adds 3.2 x 3.66 = 11.7 to a diagonal of 1, so a product keeps about a
    twelfth of the weight it would earn alone; an input of the line, at 0.0001, keeps all of its own."""
    columns: np.ndarray
    penalty: float
''', '''    Example: penalty 3.2 on 3,660 products adds 3.2 x 3.66 = 11.7 to a diagonal of 1, so a product keeps about a
    twelfth of the weight it would earn alone; an input of the line, at 0.0001, keeps all of its own.

    `scale` multiplies these columns' weights once the line is solved, the other weights left as solved (experiment
    155, settings.PriorSettings.product_share): 1 as shipped.  Example: at 0.8 a product solved at +0.010 counts +0.008."""
    columns: np.ndarray
    penalty: float
    scale: float = 1.0
'''),
        ('''    """One weight per column of `total`: `_solve` on the columns `at`, 0 on the others."""
    weights = np.zeros(total.Q.shape[0])
    weights[at] = _solve(total, at, penalty, heavy)
    return weights
''', '''    """One weight per column of `total`: `_solve` on the columns `at`, 0 on the others, the `heavy` columns' times their
    `scale`."""
    weights = np.zeros(total.Q.shape[0])
    weights[at] = _solve(total, at, penalty, heavy)
    if heavy is not None and heavy.scale != 1.0:
        weights[np.asarray(heavy.columns, dtype=int)] *= float(heavy.scale)
    return weights
'''),
    ],
    "src/openrapm/second_prior.py": [
        ('''def heavy_columns(input_set: str | None) -> rating_line.HeavyColumns | None:
    """Both ends' columns of the products in the line's sums, with their penalty; None for a list without them."""
    if not reads_products(input_set):
        return None
''', '''def heavy_columns(input_set: str | None, share: float = 1.0) -> rating_line.HeavyColumns | None:
    """Both ends' columns of the products in the line's sums, with their penalty and the share of their solved weights
    the line keeps (settings.PriorSettings.product_share); None for a list without them, which takes no share."""
    if not reads_products(input_set):
        if share != 1.0:
            raise ValueError(f"a share of the products' weights, {share:g}, is for a line that reads them; "
                             f"{input_set} does not")
        return None
'''),
        ('''    return rating_line.HeavyColumns(columns=np.concatenate([at, at + len(names)]), penalty=PRODUCT_PENALTY)
''', '''    return rating_line.HeavyColumns(columns=np.concatenate([at, at + len(names)]), penalty=PRODUCT_PENALTY,
                                    scale=float(share))
'''),
        ('''                        penalty: float, nearest: int = 0, half_life: float = 0.0,
                        input_set: str | None = None) -> dict | None:
''', '''                        penalty: float, nearest: int = 0, half_life: float = 0.0,
                        input_set: str | None = None, product_share: float = 1.0) -> dict | None:
'''),
        ('''    the sums are over, a line fitted on the rating leaves out the inputs the rated season does not have
    (`missing_columns`).

''', '''    the sums are over, a line fitted on the rating leaves out the inputs the rated season does not have
    (`missing_columns`).  With `product_share`, the products' weights are that share of what the solve gives them
    (`heavy_columns`).

'''),
        ('''        return rating_line.coefficients(_line_parts(grams, season, train, half_life), n_folds, penalty,
                                        missing_columns(grams, season, input_set), heavy_columns(input_set))
''', '''        return rating_line.coefficients(_line_parts(grams, season, train, half_life), n_folds, penalty,
                                        missing_columns(grams, season, input_set),
                                        heavy_columns(input_set, product_share))
'''),
        ('''                         early_set: str = "twos_and_missed_games") -> dict:
''', '''                         early_set: str = "twos_and_missed_games", product_share: float = 1.0) -> dict:
'''),
        ('''    season the line trains on without such folds stops the fit: the early weights and the line must have seen the same
    seasons.
''', '''    season the line trains on without such folds stops the fit: the early weights and the line must have seen the same
    seasons.  `product_share` is the line's own (`season_coefficients`), so the line held is the one the season is
    rated on.
'''),
        ('''    held = rating_line.every_weight(_line_parts(grams, season, train, half_life), penalty,
                                    missing_columns(grams, season, input_set), heavy_columns(input_set))
''', '''    held = rating_line.every_weight(_line_parts(grams, season, train, half_life), penalty,
                                    missing_columns(grams, season, input_set),
                                    heavy_columns(input_set, product_share))
'''),
    ],
    "src/openrapm/settings.py": [
        ('''    second_prior_halflife: float = 8.0
''', '''    second_prior_halflife: float = 8.0
    # the share of their solved weights the products of two inputs keep in the line, the same on both ends, every other
    # weight as solved (rating_line.HeavyColumns.scale; notes/DECISIONS.md, experiment 155).  1, shipped, is the line
    # as solved
    product_share: float = 1.0
'''),
    ],
    "src/openrapm/commands/build.py": [
        ('''                                                    prior.second_prior_nearest, prior.second_prior_halflife,
                                                    prior.second_prior_inputs)
''', '''                                                    prior.second_prior_nearest, prior.second_prior_halflife,
                                                    prior.second_prior_inputs, prior.product_share)
'''),
        ('''                                                prior.second_prior_halflife, prior.early_columns_set)
''', '''                                                prior.second_prior_halflife, prior.early_columns_set,
                                                prior.product_share)
'''),
        ('''              if prior.second_prior else "")
    if prior.second_prior and prior.early_columns:
''', '''              if prior.second_prior else "")
    if prior.second_prior and prior.product_share != 1.0:
        second += f"; the products of two inputs at {prior.product_share:g} of their solved weights"
    if prior.second_prior and prior.early_columns:
'''),
    ],
    "src/openrapm/commands/within_season.py": [
        ('''    early: dict | None = None
    early_set: str = PRODUCT.prior.early_columns_set


def fold_lines(''', '''    early: dict | None = None
    early_set: str = PRODUCT.prior.early_columns_set
    product_share: float = 1.0   # PriorSettings.product_share of the saved boosters' build


def fold_lines('''),
        ('''    fade = f", a training season counted half for every {half_life:g} seasons from the rated one" if half_life else ""
''', '''    fade = f", a training season counted half for every {half_life:g} seasons from the rated one" if half_life else ""
    # boosters saved before the share was a setting were rated with the line as solved
    product_share = float(saved_prior_settings.get("product_share", 1.0))
    if product_share != 1.0:
        fade += f", the products of two inputs at {product_share:g} of their solved weights"
'''),
        ('''                     input_set, set(trainable(cfg).seasons), half_life, early, early_set)
''', '''                     input_set, set(trainable(cfg).seasons), half_life, early, early_set, product_share)
'''),
        ('''                                                lines.folds, lines.penalty, lines.nearest, lines.half_life,
                                                lines.input_set)
''', '''                                                lines.folds, lines.penalty, lines.nearest, lines.half_life,
                                                lines.input_set, lines.product_share)
'''),
        ('''                                                      neighbours, lines.penalty, lines.nearest, lines.input_set,
                                                      lines.half_life, lines.early_set)
''', '''                                                      neighbours, lines.penalty, lines.nearest, lines.input_set,
                                                      lines.half_life, lines.early_set, lines.product_share)
'''),
    ],
    "src/openrapm/commands/cli.py": [
        ('''    if args.bags < 0:
''', '''    if args.product_share < 0:
        raise SystemExit("--product-share is 1 (the products' weights as solved, shipped) or a smaller share, 0 or more")
    if args.bags < 0:
'''),
        ('''                                 second_prior_halflife=float(args.second_prior_halflife),
''', '''                                 second_prior_halflife=float(args.second_prior_halflife),
                                 product_share=float(args.product_share),
'''),
        ('''                             "half as much for every H seasons between it and the rated one (default %(default)s)")
    parser.add_argument("--box-first"''', '''                             "half as much for every H seasons between it and the rated one (default %(default)s)")
    parser.add_argument("--product-share", type=float, default=PRODUCT.prior.product_share, metavar="S",
                        help="the share of their solved weights the products of two inputs keep in Box Adj's line, "
                             "every other weight as solved (default %(default)s, shipped)")
    parser.add_argument("--box-first"'''),
    ],
    "PIPELINE.md": [
        ('''  `second_prior_halflife`, 8 (experiment 141). The line''',
         '''  `product_share`, 1, the products' weights as solved (experiment 155, `--product-share`);
  `second_prior_halflife`, 8 (experiment 141). The line'''),
    ],
}
for name, edits in EDITS.items():
    path = Path(name)
    raw = path.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    for old, new in edits:
        assert text.count(old) == 1, (name, text.count(old), old[:90])
        text = text.replace(old, new)
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    print(name, len(edits), "CRLF" if crlf else "LF")
