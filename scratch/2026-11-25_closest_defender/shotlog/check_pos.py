"""How many of the 2014-15 shooters and defenders in the log have a position from their starts, not from height."""
from common import bio, joined

j = joined()
b = bio()
ok = j[j.ok]
for name, ids in [("shooters", ok.shooter), ("true closest defenders", ok.def_id)]:
    u = ids.unique()
    f = b.pos_from_height.reindex(u).fillna(True)
    w = b.pos_from_height.reindex(ids).fillna(True)
    print(f"{name}: {len(u)} players, position from height for {f.mean():.3f} of players, {w.mean():.3f} of shots")
