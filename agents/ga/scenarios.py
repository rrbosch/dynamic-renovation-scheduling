"""Noise banks for the GA planner: CRN scenarios (SAA mode) or the replayed
episode (clairvoyant mode), plus the dynamics descriptor the batch simulator
needs to step either family (Gamma/Wiener or the markov chain).

SAA (DESIGN.md §2.2): a *scenario* is one sampled exogenous future over the
round's remaining horizon. Noise is keyed exactly like
``agents.rollout.rollout_noise`` — ``keyed_philox(phase_tag, seed, root-state
bytes, decision epoch, scenario index)`` — so that

* the key excludes the genome  -> common random numbers across every individual
  evaluated in a round;
* the key includes the realized root state and epoch -> each re-optimization
  round gets fresh, independent scenarios conditioned on what happened;
* the dedicated ``"ga"`` phase tag keeps the stream structurally independent
  from the evaluation harness's ``"evaluation"`` transition stream (no
  clairvoyance by construction);
* scenario sets are *nested*: growing n only appends scenarios.

Clairvoyant: ``ReplayBank`` holds the single exact realization the evaluation
harness will play (``agents.clairvoyant.replay_episode_noise``), as a
one-scenario bank with the same interface.

Gamma increments are materialized once per scenario (the ``gammaincinv``
transform is the expensive part; the shape has two values per asset, ell in
{0, 1}). The markov chain's increment depends on the current condition, so the
bank keeps the uniforms and the simulator applies the hazard per epoch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.special import gammaincinv

from env.mdp import State
from env.noise import keyed_philox

_PHASE_TAG = "ga"


@dataclass(frozen=True)
class Dynamics:
    """Vectorised transition parameters of one EnvConfig (both families)."""
    kind: str                 # 'gamma_wiener' | 'markov'
    K: int                    # markov states
    hazard: str               # 'uniform' | 'escalating'
    f: float                  # restrict_degrad_multiplier
    a0: np.ndarray            # (N,) alpha0*dt        (Gamma shape, ell = 0)
    a1: np.ndarray            # (N,) f*alpha0*dt      (Gamma shape, ell = 1)
    beta: np.ndarray          # (N,)
    x: np.ndarray             # (N,) markov base hazard (escalating x_i / uniform p_i)
    geometric_ren: bool       # markov + any sigma_h > 0 -> geometric completion
    mu_dt: np.ndarray         # (N,) mu_h*dt
    sig_sqdt: np.ndarray      # (N,) sigma_h*sqrt(dt)
    q_geo: np.ndarray         # (N,) min(mu_h*dt, 1): geometric completion prob

    @classmethod
    def from_config(cls, cfg) -> 'Dynamics':
        N = int(cfg.n_assets)
        alpha0 = np.asarray(cfg.alpha0, dtype=float)
        beta = np.asarray(cfg.beta, dtype=float)
        dt = float(cfg.dt)
        f = float(cfg.restrict_degrad_multiplier)
        mu = np.broadcast_to(np.asarray(cfg.mu_h, dtype=float), (N,)).copy()
        sig = np.broadcast_to(np.asarray(cfg.sigma_h, dtype=float), (N,)).copy()
        kind = str(getattr(cfg, 'dynamics', 'gamma_wiener'))
        K = int(getattr(cfg, 'markov_n_states', 10))
        hazard = str(getattr(cfg, 'markov_hazard', 'uniform'))
        e_fail = beta / alpha0
        if hazard == 'uniform':
            x = K * dt / e_fail
        elif hazard == 'escalating':
            x = (2.0 - 2.0 ** (1 - K)) * dt / e_fail
        else:
            raise ValueError(f"unknown markov hazard {hazard!r}")
        geo = kind == 'markov' and not bool(np.all(sig == 0.0))
        return cls(kind=kind, K=K, hazard=hazard, f=f,
                   a0=np.maximum(alpha0 * dt, 1e-12),
                   a1=np.maximum(f * alpha0 * dt, 1e-12), beta=beta, x=x,
                   geometric_ren=geo, mu_dt=mu * dt, sig_sqdt=sig * np.sqrt(dt),
                   q_geo=np.minimum(mu * dt, 1.0))

    def markov_pc(self, d: np.ndarray, ell: np.ndarray) -> np.ndarray:
        """Clamped advance probability at condition ``d`` under restriction
        ``ell`` (any leading shape, last axis = assets) — mirrors
        env.degradation.markov_degrade_step at det_blend = 0."""
        if self.hazard == 'escalating':
            y = np.clip(np.round(d * self.K), 0, self.K - 1)
            p = self.x * 2.0 ** y
        else:
            p = np.broadcast_to(self.x, d.shape)
        p = (1.0 - (1.0 - self.f) * ell) * p
        return np.minimum(p, 1.0)


class NoiseSlice(NamedTuple):
    u: np.ndarray                 # (S, H, N) uniforms
    eps: np.ndarray               # (S, H, N) standard normals
    incr0: np.ndarray | None      # (S, H, N) Gamma increments, ell = 0 (None: markov)
    incr1: np.ndarray | None      # (S, H, N) Gamma increments, ell = 1


class _Bank:
    """Common storage: u/eps (n, H, N) plus Gamma increments when applicable."""

    def __init__(self, cfg, horizon: int):
        self.dyn = Dynamics.from_config(cfg)
        self.horizon = int(horizon)
        self.n_assets = int(cfg.n_assets)
        self.n = 0
        self.u: np.ndarray | None = None
        self.eps: np.ndarray | None = None
        self.incr0: np.ndarray | None = None
        self.incr1: np.ndarray | None = None

    def _append(self, u_new: np.ndarray, eps_new: np.ndarray) -> None:
        d = self.dyn
        if d.kind == 'gamma_wiener':
            i0 = gammaincinv(d.a0[None, None, :], u_new) / d.beta[None, None, :]
            i1 = gammaincinv(d.a1[None, None, :], u_new) / d.beta[None, None, :]
        else:
            i0 = i1 = None
        if self.n == 0:
            self.u, self.eps, self.incr0, self.incr1 = u_new, eps_new, i0, i1
        else:
            self.u = np.concatenate([self.u, u_new], axis=0)
            self.eps = np.concatenate([self.eps, eps_new], axis=0)
            if i0 is not None:
                self.incr0 = np.concatenate([self.incr0, i0], axis=0)
                self.incr1 = np.concatenate([self.incr1, i1], axis=0)
        self.n += u_new.shape[0]

    def ensure(self, n: int) -> None:      # overridden by ScenarioBank
        if n > self.n:
            raise ValueError(f"bank holds {self.n} scenario(s), {n} requested")

    def slices(self, lo: int, hi: int) -> NoiseSlice:
        self.ensure(hi)
        return NoiseSlice(self.u[lo:hi], self.eps[lo:hi],
                          None if self.incr0 is None else self.incr0[lo:hi],
                          None if self.incr1 is None else self.incr1[lo:hi])


class ScenarioBank(_Bank):
    """Lazily materialized, nested CRN scenario set for one SAA round."""

    def __init__(self, seed: int, root_state: State, t0: int, horizon: int, cfg):
        super().__init__(cfg, horizon)
        self._seed = int(seed)
        self._root_bytes = root_state.features().tobytes()
        self._t0 = int(t0)

    def ensure(self, n: int) -> None:
        """Materialize scenarios up to count ``n`` (no-op if already there)."""
        n = int(n)
        if n <= self.n:
            return
        H, N = self.horizon, self.n_assets
        k = n - self.n
        u_new = np.empty((k, H, N))
        eps_new = np.empty((k, H, N))
        for i, j in enumerate(range(self.n, n)):
            g = keyed_philox(_PHASE_TAG, self._seed, self._root_bytes, self._t0, j)
            u_new[i] = g.random((H, N))
            eps_new[i] = g.standard_normal((H, N))
        self._append(u_new, eps_new)


class ReplayBank(_Bank):
    """The evaluation episode's exact noise as a one-scenario bank
    (clairvoyant mode). ``d_init`` is the episode's realized start condition."""

    def __init__(self, env, phase: str, episode_idx: int, base_seed: int, horizon: int):
        from agents.clairvoyant import replay_episode_noise
        super().__init__(env.config, horizon)
        u, eps, d_init = replay_episode_noise(env, phase, int(episode_idx),
                                              int(base_seed), int(horizon))
        self.d_init = d_init
        self._append(u[None, :, :], eps[None, :, :])

    @property
    def u_col(self) -> np.ndarray:
        return self.u[0]

    @property
    def eps_col(self) -> np.ndarray:
        return self.eps[0]


class CENoiseBank(_Bank):
    """Certainty-equivalent deterministic 'noise' (SAA seeds): a constant
    per-asset uniform (CDF at the mean increment, or a fixed quantile) and
    zero normals, so the seed DPs see mean-rate degradation and mean-duration
    renovations — non-anticipative by construction."""

    def __init__(self, cfg, horizon: int, u_star: np.ndarray):
        super().__init__(cfg, horizon)
        H, N = self.horizon, self.n_assets
        u = np.broadcast_to(np.asarray(u_star, dtype=float)[None, :], (H, N)).copy()
        self._append(u[None, :, :], np.zeros((1, H, N)))


def n_schedule(frac_elapsed: float, n_min: int, n_max: int) -> int:
    """Geometric scenario-count schedule n(f) = n_min * (n_max/n_min)^f.

    ``frac_elapsed`` is the round's elapsed budget fraction in [0, 1]; works
    identically under wall-clock and generation budgets (DESIGN.md §2.6).
    """
    f = min(max(float(frac_elapsed), 0.0), 1.0)
    if n_max <= n_min:
        return int(n_min)
    return int(round(n_min * (n_max / n_min) ** f))
