import pandas as pd, numpy as np
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
for season in (1999, 2016):
    g = pd.read_parquet(f"outputs/wing_defense/stints/stints_{season}.parquet")
    print(season, g.shape)
    print(g.dtypes.to_string())
    print(g.head(3).T.to_string())
    po = g[g.playoffs == 1]
    print("playoff game ids sample:", sorted(po.game_id.unique())[:5], sorted(po.game_id.unique())[-5:], po.game_id.nunique())
    print("game id prefixes:", g.game_id.str[:3].value_counts().to_dict())
    # is each game held back whole (both sides) in a fold?
    k = g.groupby(["repeat", "game_id"]).agg(folds=("fold", "nunique"), sides=("is_home_off", "nunique"))
    print("folds per (repeat, game):", k.folds.value_counts().to_dict(), "sides:", k.sides.value_counts().to_dict())
    print("repeats per game:", g.groupby("game_id").repeat.nunique().value_counts().to_dict())
    print("w sum by repeat:", g.groupby("repeat").w.sum().round(0).to_dict(), "playoff share", (po.w.sum() / g.w.sum()).round(4))
    print("y describe (per 100):", np.average(g.y, weights=g.w).round(2), "playoff mean y", np.average(po.y, weights=po.w).round(2))
    print("fold sizes:", g.groupby(["repeat", "fold"]).w.sum().round(0).to_dict())
    print("playoffs share by fold:", (po.groupby(["repeat", "fold"]).w.sum() / g.groupby(["repeat", "fold"]).w.sum()).round(3).to_dict())
