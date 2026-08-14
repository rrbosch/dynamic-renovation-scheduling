"""Seed plans: per-asset certainty-equivalent DP under F1 travel (DESIGN.md §2.4).

The note: "Start with naive/additive traffic and make plan per asset, ignoring
network effects. Start GA with that as starting individual." Under F1 additive
travel the joint problem separates by asset, so the concatenation of per-asset
optima IS the F1-optimal joint plan. We reuse the clairvoyant's exact per-asset
DP (``agents.clairvoyant.perasset_dp``) but feed it *certainty-equivalent*
noise instead of replayed noise — the seed stays non-anticipative:

* degradation uniforms ``u* = gammainc(alpha*dt, alpha*dt)`` — the CDF at the
  mean increment, so the deterministic path degrades at the mean rate (the
  median u=0.5 of this skewed Gamma would systematically under-degrade);
* Wiener normals = 0 — renovations take their mean duration.

The travel penalty handed to the DP is the asset's own F1 marginal per
capacity class, constant over epochs and *undiscounted* (``perasset_dp``
discounts internally): tp[normal]=0, tp[restricted]=ct_res_i,
tp[renovating]=ct_ren_i.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammainc

from env.mdp import InfraEnv, State
from agents.clairvoyant import perasset_dp, _asset_params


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


def build_dp_seed(env, root: State, horizon: int,
                  f1_lut: tuple[np.ndarray, np.ndarray],
                  quantile, n_grid: int, nf_max: int) -> np.ndarray:
    """Per-asset CE-DP plan (H, N) uint8 from the root state.

    ``perasset_dp`` assumes a free asset (h=ell=r=nf=0), which holds at t0=0
    after ``env.reset``; if ever called from a non-free root the seed is merely
    approximate — the GA's projection semantics keep it valid as an intent.
    """
    cfg = env.config
    n = cfg.n_assets
    ct_ren, ct_res = f1_lut
    u_star = ce_uniform(cfg.alpha0, cfg.dt, quantile)
    genome = np.zeros((horizon, n), dtype=np.uint8)
    eps_col = np.zeros(horizon)
    for i in range(n):
        p = _asset_params(cfg, i)
        tp = np.zeros((3, horizon))
        tp[1, :] = ct_res[i]
        tp[2, :] = ct_ren[i]
        u_col = np.full(horizon, u_star[i])
        genome[:, i] = perasset_dp(
            p, float(root.d[i]), u_col, eps_col, horizon, cfg.gamma,
            travel_penalty=tp, n_grid=n_grid, nf_max=nf_max,
        ).astype(np.uint8)
    return genome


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
