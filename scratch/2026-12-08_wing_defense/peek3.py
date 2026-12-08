import time, numpy as np, pandas as pd
from openrapm.data.config import load_config
from openrapm.data.designs import DesignCache
cfg = load_config()
t = time.time()
d = DesignCache(cfg, keep=1).season(2024, "pts")
print("loaded", time.time() - t)
print(type(d)); print([a for a in dir(d) if not a.startswith("_")])
print(d.rows.shape, list(d.rows.columns)); print(d.rows.head(3).T)
print(list(d.spec.context_names))
print(d.games.head(3).T)
print({k: getattr(v, "shape", None) for k, v in d.parts.items()})
