"""Read-only: outputs/prior_models_rebuilt_base.pkl (2.2 GB, about 5.5 GB in memory) split into one file a season, so a
screen process holds one season's boosters and not thirty.  Each file is commands.within_season.load_models' dict
with `meta` and the one season, under the plain names.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/split_models.py
"""
import pickle
import sys

from openrapm.commands.within_season import load_models
from openrapm.data.config import load_config, resolve

cfg = load_config()
saved = load_models(resolve(cfg, "outputs"), "rebuilt_base")
out = resolve(cfg, "outputs") / "direct" / "looks" / "models"
out.mkdir(parents=True, exist_ok=True)
for season in sorted(key for key in saved if key != "meta"):
    with open(out / f"season_{season}.pkl", "wb") as handle:
        pickle.dump({"meta": saved["meta"], season: saved[season]}, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(season, flush=True)
sys.exit(0)
