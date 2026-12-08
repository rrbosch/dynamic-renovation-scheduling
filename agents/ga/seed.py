"""Seed plans for the GA population (CLAIRVOYANT_DESIGN.md §7; user directive
2026-09-08).

Constructive seed — the analogue of the PLBE paper's weighted-slack heuristic
with the per-asset DP as the placement rule: take a random permutation of the
asset portfolio and, in that order, solve each asset's exact per-asset DP
(``agents.clairvoyant.perasset_dp``, Gamma grid or exact markov grid) with

* the already-placed assets' plans held fixed — their realized closure classes
  over the horizon (from the seed noise path) form the joint pattern that the
  asset's 3-way travel lookup is priced against: cached exact value where
  present, otherwise the F1 additive estimate (``seed_lookup='f1'``) or an exact
  TAP solve (``'exact'``). The surrogate is deliberately NOT used here: trained
  on a few hundred patterns it mispriced single closures by ~100x and turned
  every seed into a do-nothing plan (ana20_mk check, 2026-09-08);
* the not-yet-placed assets treated as if they did not exist: their genes are
  NONE, so they are never closed (class normal in every pattern) and contribute
  nothing to the asset's lookup.

Noise for the DP and for the partial-plan classes: the replayed episode noise in
clairvoyant mode; a certainty-equivalent path (constant per-asset uniform at the
mean increment or a fixed quantile, zero normals) in SAA mode — non-anticipative
by construction.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammainc

from env.mdp import InfraEnv, State
from agents.clairvoyant import perasset_dp, _asset_params
from agents.ga.patterns import PatternCostCache
from agents.ga.simulate import closure_trajectory


def ce_uniform(alpha0: np.ndarray, dt: float, quantile) -> np.ndarray:
    """Per-asset CE degradation uniform: 'mean' -> CDF at the mean, else the
    float quantile itself, shape (N,)."""
    a = np.maximum(np.asarray(alpha0, dtype=float) * dt, 1e-12)
    if quantile == 'mean':
        return gammainc(a, a)                    # P(X <= E[X]) for Gamma(a, 1)
    q = float(quantile)
    if not (0.0 < q < 1.0):
        raise ValueError(f"seed quantile must be in (0,1) or 'mean', got {quantile!r}")
    return np.full(a.shape, q)


def asset_penalty_lut(kappa: np.ndarray, i: int, cache: PatternCostCache, f1,
                      lookup: str = 'gated', gate_mape: float = 0.25) -> tuple[np.ndarray, dict]:
    """(3, H) undiscounted travel penalty for asset ``i`` given the other assets'
    closure classes ``kappa`` (H, N): row k = joint pattern cost with asset i in
    class k. Cached exact values where present; otherwise, by ``lookup``:
    ``'gated'`` (default; PLBE's F2 with a deployment gate, Robbert 2026-10-18) —
    the pricing surrogate once its rolling out-of-sample MAPE is below ``gate_mape``
    (``cache.pricer_ready``), exact solves until then; ``'exact'`` — always solve;
    ``'f1'`` — the additive estimate (ignores congestion between closures: it
    clusters renovations); ``'surrogate'`` — the pruning surrogate's bound once
    fitted (F1 before). The other assets' share is the same in every row, so only
    differences between rows matter to a DP."""
    if lookup not in ('gated', 'f1', 'exact', 'surrogate'):
        raise ValueError(f"lookup must be 'gated', 'f1', 'exact' or 'surrogate', got {lookup!r}")
    H = kappa.shape[0]
    lut = np.zeros((3, H))
    n_exact = n_estimated = 0
    lookup, use_sur = _resolve_lookup(cache, lookup, gate_mape)
    for k in range(3):
        rows = kappa.copy()
        rows[:, i] = k
        vals, ne, nest = _price_rows(rows, cache, f1, lookup, use_sur)
        n_exact += ne
        n_estimated += nest
        lut[k] = vals
    return lut, {'exact_solves': n_exact, 'estimated': n_estimated}


def _resolve_lookup(cache: PatternCostCache, lookup: str, gate_mape: float):
    use_sur = lookup == 'surrogate' and cache.surrogate_trained()
    if lookup == 'gated':
        lookup = 'pricer' if cache.pricer_ready(gate_mape) else 'exact'
    return lookup, use_sur


def _price_rows(rows: np.ndarray, cache: PatternCostCache, f1, lookup: str,
                use_sur: bool) -> tuple[np.ndarray, int, int]:
    """Travel of each closure row (M, N): cached exact values, else by ``lookup``."""
    table = cache.table
    uniq, inv = np.unique(rows, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    gids = table.ids_for(uniq)
    vals = np.empty(len(gids))
    miss = []
    n_exact = n_estimated = 0
    for j, g in enumerate(gids):
        g = int(g)
        if cache.has(g):
            vals[j] = cache.value(g)
        elif lookup == 'exact':
            vals[j] = cache.solve(g)
            n_exact += 1
        else:
            miss.append(j)
    if miss:
        if lookup == 'pricer':
            n0 = cache.n_audit
            vals[miss] = cache.price(gids[miss])
            n_exact += cache.n_audit - n0            # audit / support-guard solves
        elif use_sur:
            vals[miss] = cache.bounds(gids[miss])
        else:
            vals[miss] = f1.cost_from_config_batch(uniq[miss])
        n_estimated += len(miss)
    return vals[inv], n_exact, n_estimated


def asset_penalty_lut_marg(marg: np.ndarray, i: int, cache: PatternCostCache, f1,
                           lookup: str = 'gated', gate_mape: float = 0.25,
                           cap: int = 4, eps: float = 0.05) -> tuple[np.ndarray, dict]:
    """``asset_penalty_lut`` under random durations (D29): the other assets' closure
    classes are random, with per-epoch marginals ``marg`` (H, N, 3); row k is the
    EXPECTED pattern cost with asset i in class k over the others' ``cap`` most probable
    joint patterns (renormalised; agents/ga/analytical_random.py::enumerate_patterns).
    Proposal quality only — acceptance is on the exact analytical fitness."""
    from agents.ga.analytical_random import enumerate_patterns
    if lookup not in ('gated', 'f1', 'exact', 'surrogate'):
        raise ValueError(f"lookup must be 'gated', 'f1', 'exact' or 'surrogate', got {lookup!r}")
    H, N, _ = marg.shape
    others = np.array(marg, dtype=float, copy=True)
    others[:, i] = (1.0, 0.0, 0.0)
    rows, w, ts = [], [], []
    for t in range(H):
        for row, p in enumerate_patterns(others[t], cap, eps):
            rows.append(row)
            w.append(p)
            ts.append(t)
    rows = np.array(rows, dtype=np.uint8)
    w = np.asarray(w)
    ts = np.asarray(ts)
    lookup, use_sur = _resolve_lookup(cache, lookup, gate_mape)
    lut = np.zeros((3, H))
    n_exact = n_estimated = 0
    for k in range(3):
        rk = rows.copy()
        rk[:, i] = k
        vals, ne, nest = _price_rows(rk, cache, f1, lookup, use_sur)
        n_exact += ne
        n_estimated += nest
        np.add.at(lut[k], ts, w * vals)
    return lut, {'exact_solves': n_exact, 'estimated': n_estimated}


def closure_context(env, root: State, X: np.ndarray, u: np.ndarray, eps: np.ndarray):
    """The other assets' closure information the per-asset proposals plan against:
    deterministic classes (H, N) from ``closure_trajectory`` under fixed durations; under
    random durations (D29) the analytical model's class marginals (H, N, 3)."""
    from agents.ga.analytical_random import class_marginals, durations_random
    if durations_random(env.config):
        return class_marginals(env.config, root, X)
    return closure_trajectory(env, root, X, u, eps)


def context_lut(ctx: np.ndarray, i: int, cache: PatternCostCache, f1, lookup: str = 'gated',
                gate_mape: float = 0.25) -> tuple[np.ndarray, dict]:
    """``asset_penalty_lut`` for a class context, ``asset_penalty_lut_marg`` for marginals."""
    if ctx.ndim == 3:
        return asset_penalty_lut_marg(ctx, i, cache, f1, lookup, gate_mape)
    return asset_penalty_lut(ctx, i, cache, f1, lookup, gate_mape)


def build_constructive_seed(env, root: State, horizon: int,
                            u: np.ndarray, eps: np.ndarray,
                            cache: PatternCostCache, f1, rng: np.random.Generator,
                            n_grid: int = 64, nf_max: int = 12,
                            lookup: str = 'gated', proposer=None,
                            gate_mape: float = 0.25) -> tuple[np.ndarray, dict]:
    """One constructive seed (H, N) uint8 plus build statistics.

    ``u``/``eps`` are the (H, N) noise columns the DPs plan against; ``f1`` an
    AdditiveTravel model (used when ``lookup='f1'`` for uncached patterns).
    ``proposer`` (analytical mode): an ``analytical_dp.AnalyticalProposer`` whose
    ``column(i, lut)`` replaces the CE ``perasset_dp`` — the seeds then minimise the
    asset's expected cost under the analytical model (2026-10-18; no certainty-
    equivalent path anywhere in analytical mode).
    """
    if lookup not in ('gated', 'f1', 'exact', 'surrogate'):
        raise ValueError(f"lookup must be 'gated', 'f1', 'exact' or 'surrogate', got {lookup!r}")
    cfg = env.config
    N = cfg.n_assets
    H = int(horizon)
    X = np.zeros((H, N), dtype=np.uint8)
    perm = rng.permutation(N)
    n_exact = 0
    n_estimated = 0
    for i in perm:
        # Closure classes of the placed assets over the horizon (unplaced assets
        # have NONE genes -> class 0 throughout: they "do not exist").
        kappa = closure_context(env, root, X, u, eps)    # (H, N), or (H, N, 3) marginals
        lut, st = context_lut(kappa, int(i), cache, f1, lookup, gate_mape)
        n_exact += st['exact_solves']
        n_estimated += st['estimated']
        if proposer is not None:                    # analytical mode (analytical_dp.py)
            X[:, i] = proposer.column(int(i), lut)
            continue
        p = _asset_params(cfg, int(i))
        X[:, i] = perasset_dp(
            p, float(root.d[i]), u[:, i], eps[:, i], H, cfg.gamma,
            travel_penalty=lut, n_grid=n_grid, nf_max=nf_max,
        ).astype(np.uint8)
    return X, {'seed_exact_solves': n_exact, 'seed_estimated': n_estimated,
               'seed_order': perm.tolist()}


def force_renovate_failed(genome: np.ndarray, root: State, d_fail: float,
                          lead_epochs: int) -> np.ndarray | None:
    """Copy of ``genome`` with renovate-now forced for currently-failed assets
    the plan does not address within ``lead_epochs``; None if nothing to fix.

    Targeted reseed for re-optimization rounds (DESIGN.md §2.4): a failed
    asset's per-asset DP answer is renovate-now, so no DP re-run is needed.
    """
    failed = (root.d >= d_fail) & (root.h == 0.0)
    if not failed.any():
        return None
    H = genome.shape[0]
    w = min(int(lead_epochs), H)
    out = None
    for i in np.nonzero(failed)[0]:
        if not (genome[:w, i] == InfraEnv.ACTION_RENOVATE).any():
            if out is None:
                out = genome.copy()
            out[0, i] = InfraEnv.ACTION_RENOVATE
    return out
