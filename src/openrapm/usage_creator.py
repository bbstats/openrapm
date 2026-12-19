"""Who created each play, and on an assisted make, the passer or the shooter (the owner, 2026-12-18: "we just need a
better target"; after usage.py, whose x, the passer's share of an assisted make, had to be chosen by hand).

Every play of a lineup ends one of 25 ways: one of the five ends it alone (an unassisted make, any miss, a free-throw
trip that ends a play, a turnover), or passer a assists shooter s on a make (20 ordered pairs).  The model says how:

    one of the five creates the play           p[i] = exp(create[i]) over the five's total
    the creator then does one of three things  alone[i], feed[i], fed[i], adding to 1:
        alone   ends it himself, no assist
        feed    passes, and the teammate he hits makes it: an assist for him
        fed     scores it himself, and a teammate is credited the assist
    the teammate a feed goes to                in proportion to exp(catch[s]) over the other four
    the teammate credited on a fed make        in proportion to exp(credit[a]) over the other four

    P(i ends it alone)   = p[i] alone[i]
    P(a assists s)       = p[a] feed[a] catch-share(s | not a)  +  p[s] fed[s] credit-share(a | not s)
                           the passer created it                   the shooter created it

The 25 chances add to 1.  On one assisted make, x = the passer's term over both: the share of it the passer created.
What tells the terms apart is how the counts move with the lineup: if a's assists to s rise and fall with a's own share
of creation, the passer creates them; if they move with s's share, the shooter does.

Versions
    passer   fed = 0: every assisted make created by the passer, x = 1
    shooter  feed = 0: every assisted make created by the shooter, x = 0
    both     both terms; x comes out of the fit, per assisted make, per player, per season

Each player's feed and fed are the league's logits plus his own deviation; every per-player number is pulled toward 0
by a ridge of `RIDGE` (create, catch and credit only matter within a lineup, so 0 is the league's middle).  A player the
fit never saw scores at 0.  Fitted by L-BFGS on the stint counts (stint_parser.USAGE_COUNTERS, PAIR_COLUMNS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

VERSIONS = ("passer", "shooter", "both")
RIDGE = 1.0
SLOTS = range(1, 6)
PLAYER_PARAMETERS = ("create", "feed", "fed", "catch", "credit")


def play_counts(stints: pd.DataFrame) -> dict:
    """Each stint's offense, both sides stacked: `lineup` (rows x 5 ids), `alone` (rows x 5: unassisted attempts, misses
    included, plus trips and turnovers), `pairs` (rows x 5 x 5, passer by shooter, the diagonal 0) and `game_id`.
    An assisted make whose passer was not found, or was off the lineup, is in neither."""
    if "astpair_s1s2_h" not in stints.columns:
        raise ValueError("these stints have no assist pairs: parse them again (stint_parser.PAIR_COLUMNS)")
    lineups, alone, pairs, games = [], [], [], []
    def col(name):
        return stints[name].to_numpy(float)

    for side in "ha":
        lineups.append(stints[[f"{side}{k}" for k in SLOTS]].to_numpy(np.int64))
        alone.append(np.stack([col(f"fg2a_s{k}_{side}") + col(f"fg3a_s{k}_{side}") - col(f"afgm_s{k}_{side}")
                               + col(f"trip_s{k}_{side}") + col(f"tov_s{k}_{side}") for k in SLOTS], axis=1))
        block = np.zeros((len(stints), 5, 5))
        for a in SLOTS:
            for s in SLOTS:
                if a != s:
                    block[:, a - 1, s - 1] = col(f"astpair_s{a}s{s}_{side}")
        pairs.append(block)
        games.append(stints["game_id"].astype(str).to_numpy())
    out = dict(lineup=np.vstack(lineups), alone=np.vstack(alone), pairs=np.concatenate(pairs),
               game_id=np.concatenate(games))
    keep = (out["alone"].sum(1) + out["pairs"].sum((1, 2))) > 0
    return {key: value[keep] for key, value in out.items()}


def _excluding(values: torch.Tensor) -> torch.Tensor:
    """(rows x 5 x 5): log of exp(values[s]) over the total of the four other than the row's own slot, [own, s]."""
    eye = torch.eye(5, dtype=torch.bool, device=values.device)
    spread = values[:, None, :].expand(-1, 5, -1).masked_fill(eye, float("-inf"))
    return values[:, None, :] - torch.logsumexp(spread, dim=2, keepdim=True)


def log_chances(players: dict, league: dict, version: str):
    """(log P(alone), rows x 5; log P(a assists s), rows x 5 x 5; log of the passer's term, same shape), from each
    row's five players' numbers `players` (name -> rows x 5) and the league's logits `league`."""
    log_p = torch.log_softmax(players["create"], dim=1)
    zero = torch.zeros_like(log_p)
    feed = league["feed"] + players["feed"]
    fed = league["fed"] + players["fed"]
    if version == "passer":
        fed = torch.full_like(fed, float("-inf"))
    elif version == "shooter":
        feed = torch.full_like(feed, float("-inf"))
    mode = torch.log_softmax(torch.stack([zero, feed, fed], dim=2), dim=2)
    log_alone = log_p + mode[..., 0]
    by_passer = (log_p + mode[..., 1])[:, :, None] + _excluding(players["catch"])            # [a, s]
    by_shooter = ((log_p + mode[..., 2])[:, :, None] + _excluding(players["credit"])).transpose(1, 2)   # [a, s]
    eye = torch.eye(5, dtype=torch.bool, device=log_p.device)
    log_pair = torch.logaddexp(by_passer, by_shooter).masked_fill(eye, 0.0)
    return log_alone, log_pair, by_passer.masked_fill(eye, 0.0)


def _tensors(data: dict, device: str):
    return (torch.tensor(data["alone"], dtype=torch.float64, device=device),
            torch.tensor(data["pairs"], dtype=torch.float64, device=device))


def fit(data: dict, version: str, ridge: float = RIDGE, device: str = "cpu", max_iter: int = 500,
        start: dict | None = None, rounds: int = 20) -> dict:
    """Every player's numbers and the league's logits, by maximum likelihood with the ridge, from `start` (a fitted
    model) or from 0 and league logits of -1.  L-BFGS is run in rounds of `max_iter` until a round moves the loss by
    less than 1e-9 of itself.  Returns {"players": DataFrame indexed by player id, columns PLAYER_PARAMETERS; "league":
    {"feed", "fed"}; "loss": the minimized loss, ridge included; "log_likelihood": without it; "plays"; "rounds"}."""
    if version not in VERSIONS:
        raise ValueError(f"version is one of {VERSIONS}, not {version}")
    ids, flat = np.unique(data["lineup"].ravel(), return_inverse=True)
    index = torch.tensor(flat.reshape(data["lineup"].shape), device=device)
    alone, pairs = _tensors(data, device)
    plays = float(alone.sum() + pairs.sum())
    begin = (start["players"].reindex(ids).fillna(0.0) if start is not None
             else pd.DataFrame(0.0, index=ids, columns=list(PLAYER_PARAMETERS)))
    theta = {name: torch.tensor(begin[name].to_numpy(), dtype=torch.float64, device=device, requires_grad=True)
             for name in PLAYER_PARAMETERS}
    league = {name: torch.tensor(start["league"][name] if start is not None else -1.0, dtype=torch.float64,
                                 device=device, requires_grad=True)
              for name in ("feed", "fed")}
    used = [theta["create"], theta["catch"] if version != "shooter" else None,
            theta["credit"] if version != "passer" else None, theta["feed"] if version != "shooter" else None,
            theta["fed"] if version != "passer" else None,
            league["feed"] if version != "shooter" else None, league["fed"] if version != "passer" else None]
    used = [t for t in used if t is not None]
    optimizer = torch.optim.LBFGS(used, max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                                  history_size=20, line_search_fn="strong_wolfe")

    def objective():
        players = {name: value[index] for name, value in theta.items()}
        log_alone, log_pair, _ = log_chances(players, league, version)
        log_likelihood = (alone * log_alone).sum() + (pairs * log_pair).sum()
        return -log_likelihood + ridge * sum((theta[name] ** 2).sum() for name in PLAYER_PARAMETERS), log_likelihood

    def closure():
        optimizer.zero_grad()
        loss, _ = objective()
        loss.backward()
        return loss

    previous, done = float("inf"), 0
    for done in range(1, rounds + 1):
        optimizer.step(closure)                  # returns the loss where the round STARTED, so it is read below
        with torch.no_grad():
            loss, log_likelihood = (float(value) for value in objective())
        if abs(previous - loss) <= 1e-9 * abs(loss):
            break
        previous = loss
    table = pd.DataFrame({name: theta[name].detach().cpu().numpy() for name in PLAYER_PARAMETERS},
                         index=pd.Index(ids, name="player_id"))
    return dict(players=table, league={k: float(v.detach()) for k, v in league.items()}, loss=loss,
                log_likelihood=log_likelihood, plays=plays, version=version, rounds=done)


def _looked_up(model: dict, lineup: np.ndarray, device: str) -> dict:
    """name -> rows x 5 of each row's players' numbers; a player the fit never saw reads 0."""
    table = model["players"].reindex(lineup.ravel()).fillna(0.0)
    return {name: torch.tensor(table[name].to_numpy().reshape(lineup.shape), dtype=torch.float64, device=device)
            for name in PLAYER_PARAMETERS}


def score(model: dict, data: dict, device: str = "cpu") -> dict:
    """The log likelihood of what happened in `data` under a fitted `model`: total, plays, per play."""
    with torch.no_grad():
        league = {k: torch.tensor(v, dtype=torch.float64, device=device) for k, v in model["league"].items()}
        log_alone, log_pair, _ = log_chances(_looked_up(model, data["lineup"], device), league, model["version"])
        alone, pairs = _tensors(data, device)
        total = float((alone * log_alone).sum() + (pairs * log_pair).sum())
        plays = float(alone.sum() + pairs.sum())
    return dict(log_likelihood=total, plays=plays, per_play=total / plays if plays else float("nan"))


def passer_shares(model: dict, data: dict, device: str = "cpu") -> dict:
    """x, the share of assisted makes the passer created, under a fitted model: over every assisted make in `data`,
    and per player as passer and as shooter (DataFrame: player_id, assists, x_as_passer, assisted_makes,
    x_as_shooter)."""
    with torch.no_grad():
        league = {k: torch.tensor(v, dtype=torch.float64, device=device) for k, v in model["league"].items()}
        _, log_pair, by_passer = log_chances(_looked_up(model, data["lineup"], device), league, model["version"])
        share = torch.exp(by_passer - log_pair).cpu().numpy()
    pairs = data["pairs"]
    weighted = pairs * share
    lineup = data["lineup"]
    passer_ids = np.repeat(lineup[:, :, None], 5, axis=2).ravel()
    shooter_ids = np.repeat(lineup[:, None, :], 5, axis=1).ravel()
    frame = pd.DataFrame({"passer": passer_ids, "shooter": shooter_ids, "n": pairs.ravel(), "nx": weighted.ravel()})
    frame = frame[frame.n > 0]
    as_passer = frame.groupby("passer")[["n", "nx"]].sum()
    as_shooter = frame.groupby("shooter")[["n", "nx"]].sum()
    players = pd.DataFrame({"assists": as_passer.n, "x_as_passer": as_passer.nx / as_passer.n,
                            "assisted_makes": as_shooter.n, "x_as_shooter": as_shooter.nx / as_shooter.n})
    return dict(x=float(weighted.sum() / pairs.sum()) if pairs.sum() else float("nan"),
                players=players.rename_axis("player_id").reset_index())
