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

from env.degradation import markov_hazard_at, markov_hazard_table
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
    ptab: np.ndarray | None   # (N, K) markov per-state hazard table (None: gamma_wiener)
    geometric_ren: bool       # markov + any sigma_h > 0 -> geometric completion
    mu_dt: np.ndarray         # (N,) mu_h*dt
    sig_sqdt: np.ndarray      # (N,) sigma_h*sqrt(dt)
    q_geo: np.ndarray         # (N,) min(mu_h*dt, 1): geometric completion prob
    wiener_ren: bool = False  # markov + markov_renovation 'wiener' (D29): Wiener progress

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
        ptab = None
        if kind == 'markov':
            ptab = markov_hazard_table(K, dt, e_fail, hazard,
                                       float(getattr(cfg, 'markov_hazard_ratio', 1.0)))
        wiener = kind == 'markov' and str(getattr(cfg, 'markov_renovation',
                                                  'geometric')) == 'wiener'
        geo = kind == 'markov' and not bool(np.all(sig == 0.0)) and not wiener
        return cls(kind=kind, K=K, hazard=hazard, f=f,
                   a0=np.maximum(alpha0 * dt, 1e-12),
                   a1=np.maximum(f * alpha0 * dt, 1e-12), beta=beta, ptab=ptab,
                   geometric_ren=geo, mu_dt=mu * dt, sig_sqdt=sig * np.sqrt(dt),
                   q_geo=np.minimum(mu * dt, 1.0), wiener_ren=wiener)

    def markov_pc(self, d: np.ndarray, ell: np.ndarray) -> np.ndarray:
        """Clamped advance probability at condition ``d`` under restriction
        ``ell`` (any leading shape, last axis = assets) — mirrors
        env.degradation.markov_degrade_step at det_blend = 0."""
        p = markov_hazard_at(self.ptab, d, self.K)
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
        if not isinstance(eps, np.ndarray):
            raise NotImplementedError('GA clairvoyant mode under project-indexed progress '
                                      'noise (renovation_noise=project, D30)')
        self.d_init = d_init
        self._append(u[None, :, :], eps[None, :, :])

    @property
    def u_col(self) -> np.ndarray:
        return self.u[0]

    @property
    def eps_col(self) -> np.ndarray:
        return self.eps[0]


_GOLDEN = (5.0 ** 0.5 - 1.0) / 2.0


class CENoiseBank(_Bank):
    """Certainty-equivalent deterministic 'noise' (seed / coordinate-descent DPs):
    zero normals (mean-duration renovations) and a deterministic uniform path.

    gamma_wiener: a constant per-asset uniform (the CDF at the mean increment, or a
    fixed quantile) — every epoch's increment is the mean (quantile) increment.

    markov (2026-10-14): the chain advances iff ``u_t < p(state)``, so a constant
    uniform is degenerate — with u ≈ 0.7 and p = 0.08 in the low states the CE path
    never degrades and every per-asset DP answers "do nothing" (found on the syn1
    markov instances). Instead an equidistributed sequence
    ``u_t = frac(u_star_i + (t + 1)·φ + i·φ²)`` (φ the golden-ratio fraction, per-asset
    offset) advances the chain with frequency ≈ p(state) at near-regular spacing in
    every window — a typical path, deterministic, unaffected by where renovations
    reset the state. ``u_star`` then only shifts the phase (several quantiles give
    several typical paths). Non-anticipative by construction either way."""

    def __init__(self, cfg, horizon: int, u_star: np.ndarray):
        super().__init__(cfg, horizon)
        H, N = self.horizon, self.n_assets
        u_star = np.asarray(u_star, dtype=float)
        if str(getattr(cfg, 'dynamics', 'gamma_wiener')) == 'markov':
            t = np.arange(1, H + 1, dtype=float)[:, None]
            i = np.arange(N, dtype=float)[None, :]
            u = np.mod(u_star[None, :] + t * _GOLDEN + i * _GOLDEN ** 2, 1.0)
        else:
            u = np.broadcast_to(u_star[None, :], (H, N)).copy()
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
