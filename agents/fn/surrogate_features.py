"""Surrogate congestion features for value functions (I4; surrogate report §2.5).

Attached to a ValueFn via `set_feature_augmenter` — `_feats` appends the
columns to the raw 5N(+t) state features for BOTH fit and predict, so V'
learns *temporal aggregation* of a congestion signal it can already see
instead of rediscovering the combinatorial congestion map ("the value
function learns time, the surrogate knows space").

Two tiers (config `agent.extra.surrogate_features: 'static' | 'lookahead'`):

* 'static' — 5 columns per state:
    [ĝ(κ) (surrogate travel cost, €), additive-LUT sum (€),
     synergy residual ĝ − additive, #renovating, #restricted]

* 'lookahead' — static PLUS K columns of predicted congestion at t+1..t+K
  under a deterministic, analytic forward model:
    - the expected remaining lifespan of each asset is computed analytically
      from the Gamma drift and ROUNDED to the nearest integer number of
      epochs: L_i = round((d_fail − d_i) / rate_i), with
      rate_i = (1 − (1 − f_degrad)·ℓ_i) · α⁰_i · Δt / β_i;
    - the rollout assumes those lifespans hold exactly and the policy is
      Reactive(threshold = 1): renovate an asset the epoch it fails, nothing
      else. Renovations last round(1/(μ_h·Δt)) epochs (in-progress ones their
      expected remainder); completion clears the restriction flag;
    - each future closure set κ_{t+k} is priced by the surrogate in one
      batched call.

All surrogate queries run with demand tracking paused — feature computation
is bookkeeping, not search demand — and fall back to the additive LUT before
the surrogate's first fit. Deterministic; picklable for spawn workers (holds
the surrogate, whose __getstate__ handles worker snapshots).
"""
from __future__ import annotations

import numpy as np

from env.travel_model import SurrogateTravel, closure_config, pause_tracking


class SurrogateFeatureAugmenter:

    def __init__(self, surrogate: SurrogateTravel, env_config,
                 mode: str = 'static', lookahead_K: int = 8):
        if mode not in ('static', 'lookahead'):
            raise ValueError(f"mode must be 'static' or 'lookahead', got {mode!r}")
        if surrogate._additive_lut is None:
            raise ValueError("SurrogateFeatureAugmenter needs the surrogate's additive LUT "
                             "(engineered feature set).")
        self.surrogate = surrogate
        self.mode = mode
        self.K = int(lookahead_K)
        cfg = env_config
        n = cfg.n_assets
        # Per-asset dynamics constants for the analytic lookahead.
        self.n_assets = n
        self.d_fail = float(cfg.d_fail)
        self.rate0 = np.asarray(cfg.alpha0, dtype=float) * cfg.dt / np.asarray(cfg.beta, dtype=float)
        self.restrict_mult = float(cfg.restrict_degrad_multiplier)
        mu = np.broadcast_to(np.asarray(cfg.mu_h, dtype=float), (n,))
        self.ren_dur = np.maximum(1, np.rint(1.0 / (mu * cfg.dt)).astype(int))
        self.mu_dt = mu * cfg.dt

    # ------------------------------------------------------------------

    def n_columns(self) -> int:
        return 5 + (self.K if self.mode == 'lookahead' else 0)

    def __call__(self, states) -> np.ndarray:
        n = len(states)
        kappas = np.stack([closure_config(s) for s in states])       # (n, N)
        ren = (kappas == 2)
        res = (kappas == 1)
        ct_ren, ct_res = self.surrogate._additive_lut
        additive = ren @ ct_ren + res @ ct_res                       # (n,) €

        with pause_tracking(self.surrogate):
            g_hat = self.surrogate.cost_from_config_batch(kappas)    # (n,) €
            out = [g_hat, additive, g_hat - additive,
                   ren.sum(axis=1).astype(float), res.sum(axis=1).astype(float)]
            if self.mode == 'lookahead':
                future = np.stack([self._future_kappas(s) for s in states])  # (n, K, N)
                flat = future.reshape(n * self.K, self.n_assets)
                g_future = self.surrogate.cost_from_config_batch(flat)
                out.append(g_future.reshape(n, self.K))
        return np.column_stack(out)

    # ------------------------------------------------------------------

    def _future_kappas(self, state) -> np.ndarray:
        """(K, N) closure sets for t+1..t+K under the analytic forward model
        (expected lifespans hold exactly; Reactive(threshold=1) policy)."""
        N = self.n_assets
        d, h, ell = state.d, state.h, state.ell

        renovating = h > 0
        # In-progress renovations: expected remaining epochs (at least 1).
        rem = np.zeros(N, dtype=int)
        rem[renovating] = np.maximum(
            1, np.ceil(h[renovating] / self.mu_dt[renovating]).astype(int))

        # Expected epochs until failure (rounded); failed-now → renovate at k=1.
        rate = (1.0 - (1.0 - self.restrict_mult) * ell) * self.rate0
        L = np.rint((self.d_fail - d) / rate).astype(int)
        L = np.maximum(L, 0)

        # Renovation window [start, end] in future-epoch index k (1-based):
        # in-progress: [1, rem]; else Reactive(1) starts it the epoch after
        # failure: [L+1, L+dur].
        start = np.where(renovating, 1, L + 1)
        end = np.where(renovating, rem, L + self.ren_dur)

        k = np.arange(1, self.K + 1)[:, None]                        # (K, 1)
        in_ren = (k >= start[None, :]) & (k <= end[None, :])         # (K, N)
        # ℓ persists until the renovation completes, then clears.
        restricted = (ell[None, :] > 0) & ~in_ren & (k <= end[None, :])
        return np.where(in_ren, 2, np.where(restricted, 1, 0)).astype(np.uint8)
