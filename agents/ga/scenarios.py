"""CRN scenario bank for the GA planner's SAA fitness (DESIGN.md §2.2).

A *scenario* is one sampled exogenous future over the round's remaining horizon:
the Gamma-degradation uniforms and Wiener-duration normals, materialized as
transition-ready increment arrays. Noise is keyed exactly like
``agents.rollout.rollout_noise`` — ``keyed_philox(phase_tag, seed, root-state
bytes, decision epoch, scenario index)`` — so that

* the key excludes the genome  -> common random numbers across every individual
  evaluated in a round (paired comparisons, exactly the rollout-agent contract);
* the key includes the realized root state and epoch -> each re-optimization
  round gets fresh, independent scenarios conditioned on what actually happened;
* the dedicated ``"ga"`` phase tag keeps the stream structurally independent
  from the evaluation harness's ``"evaluation"`` transition stream — the planner
  can never replay the realized future (no clairvoyance by construction);
* scenario sets are *nested*: scenario ``j`` is the same object for every n,
  so growing n (the note's 10 -> 200 schedule) only appends scenarios and
  already-computed per-scenario results stay valid.

The Gamma inverse CDF (``gammaincinv``) is the expensive transform, and the
shape rate has only two values per asset (restriction latch ell in {0, 1}), so
each scenario pre-computes both increment variants once — the same
``shift0/shift1`` trick as ``agents.clairvoyant.perasset_dp`` — leaving the
per-generation simulator pure arithmetic.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaincinv

from env.mdp import State
from env.noise import keyed_philox

_PHASE_TAG = "ga"


class ScenarioBank:
    """Lazily materialized, nested CRN scenario set for one optimization round.

    Arrays are stacked as (n, H, N) and grown by appending scenarios; slices
    ``incr0[:n]`` etc. are the first-n scenario set at any moment.
    """

    def __init__(self, seed: int, root_state: State, t0: int, horizon: int,
                 alpha0: np.ndarray, beta: np.ndarray, mu_h, sigma_h,
                 dt: float, restrict_degrad_multiplier: float):
        self._seed = int(seed)
        self._root_bytes = root_state.features().tobytes()
        self._t0 = int(t0)
        self.horizon = int(horizon)
        n_assets = alpha0.shape[0] if hasattr(alpha0, 'shape') else len(alpha0)
        self.n_assets = int(n_assets)

        self._a0 = np.maximum(np.asarray(alpha0, dtype=float) * dt, 1e-12)   # (N,)
        f = float(restrict_degrad_multiplier)
        self._a1 = np.maximum(f * np.asarray(alpha0, dtype=float) * dt, 1e-12)
        self._beta = np.asarray(beta, dtype=float)
        mu = np.broadcast_to(np.asarray(mu_h, dtype=float), (self.n_assets,))
        sig = np.broadcast_to(np.asarray(sigma_h, dtype=float), (self.n_assets,))
        self._wiener_drift = -mu * dt                       # (N,)
        self._wiener_scale = sig * np.sqrt(dt)              # (N,)

        self.n = 0
        # (n, H, N) once materialized:
        self.incr0: np.ndarray | None = None   # Gamma increment, ell = 0
        self.incr1: np.ndarray | None = None   # Gamma increment, ell = 1
        self.wiener: np.ndarray | None = None  # -mu*dt + sigma*sqrt(dt)*eps

    def ensure(self, n: int) -> None:
        """Materialize scenarios up to count ``n`` (no-op if already there)."""
        n = int(n)
        if n <= self.n:
            return
        H, N = self.horizon, self.n_assets
        new_i0 = np.empty((n - self.n, H, N))
        new_i1 = np.empty((n - self.n, H, N))
        new_w = np.empty((n - self.n, H, N))
        for k, j in enumerate(range(self.n, n)):
            g = keyed_philox(_PHASE_TAG, self._seed, self._root_bytes, self._t0, j)
            u = g.random((H, N))
            eps = g.standard_normal((H, N))
            new_i0[k] = gammaincinv(self._a0[None, :], u) / self._beta[None, :]
            new_i1[k] = gammaincinv(self._a1[None, :], u) / self._beta[None, :]
            new_w[k] = self._wiener_drift[None, :] + self._wiener_scale[None, :] * eps
        if self.n == 0:
            self.incr0, self.incr1, self.wiener = new_i0, new_i1, new_w
        else:
            self.incr0 = np.concatenate([self.incr0, new_i0], axis=0)
            self.incr1 = np.concatenate([self.incr1, new_i1], axis=0)
            self.wiener = np.concatenate([self.wiener, new_w], axis=0)
        self.n = n

    def slices(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(incr0, incr1, wiener) for scenarios [lo, hi), each (hi-lo, H, N)."""
        self.ensure(hi)
        return self.incr0[lo:hi], self.incr1[lo:hi], self.wiener[lo:hi]


def n_schedule(frac_elapsed: float, n_min: int, n_max: int) -> int:
    """Geometric scenario-count schedule n(f) = n_min * (n_max/n_min)^f.

    ``frac_elapsed`` is the round's elapsed budget fraction in [0, 1]; works
    identically under wall-clock and generation budgets (DESIGN.md §2.6).
    """
    f = min(max(float(frac_elapsed), 0.0), 1.0)
    if n_max <= n_min:
        return int(n_min)
    return int(round(n_min * (n_max / n_min) ** f))
