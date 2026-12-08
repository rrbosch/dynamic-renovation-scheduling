"""Renovation-duration law of the Wiener progress model (synthesis paper D29).

Progress is the env's ``wiener_step``: at the renovate action h = 1 (post-decision),
then every epoch, the start epoch included, h <- h - mu_dt + sig_sdt * eps with
eps ~ N(0, 1), and the renovation completes at the first transition with h <= 0
(the asset is free from the next epoch). ``tau`` = the number of transitions until
completion = the number of epochs the asset is closed (class 'renovating').

``progress_pmf`` is the one source of truth for the law of tau, used by the instance
calibration, the GA's analytical evaluator, its per-asset DP and the
information-relaxation penalty. sigma = 0 reproduces the env's float arithmetic
exactly (iterated subtraction, so e.g. mu_dt = 0.1 needs 11 epochs, not 10).
For sigma > 0 the density of h is carried on a uniform cell grid on (0, h_max]: the
first transition is exact from the point mass h0, later ones map cell centres through
the Gaussian kernel (``ndtr`` cell masses, completion mass P(h <= 0) exact given the
centre, mass above h_max kept in the top cell). The grid error is checked against the
env's own ``wiener_step`` by Monte Carlo (tests/test_duration_axis.py).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import fsolve
from scipy.special import ndtr


def deterministic_duration(mu_dt: float, h0: float = 1.0, max_epochs: int = 100_000) -> int:
    """Epochs until completion with sigma = 0, by the env's own float arithmetic."""
    h = float(h0)
    for m in range(1, max_epochs + 1):
        h = h - float(mu_dt)
        if h <= 0.0:
            return m
    return max_epochs


class ProgressKernel:
    """The h-cell discretisation of one asset's Wiener progress (sigma > 0): cells on
    (0, h_max], ``push(points)`` = the exact one-step law from given remaining-work values
    (cell masses with the mass above h_max in the top cell, and the completion mass
    P(h' <= 0)), ``cell_of(h)`` = the cell holding a realised h > 0 (above h_max: top)."""

    def __init__(self, mu_dt: float, sig_sdt: float, h_top: float = 1.0,
                 n_cells: int | None = None):
        self.mu, self.sig = float(mu_dt), float(sig_sdt)
        if self.sig <= 0.0:
            raise ValueError('ProgressKernel is for sigma > 0')
        # Upward excursions of a random walk with drift -mu: P(sup > x) ~ exp(-2 mu x / sig^2).
        self.h_max = max(float(h_top), 1.0) + max(6.0 * self.sig,
                                                  12.0 * self.sig ** 2 / max(2.0 * self.mu, 1e-9))
        if n_cells is None:
            n_cells = int(np.clip(np.ceil(20.0 * self.h_max / self.sig), 400, 4000))
        self.edges = np.linspace(0.0, self.h_max, int(n_cells) + 1)
        self.cen = 0.5 * (self.edges[:-1] + self.edges[1:])

    def push(self, points):
        """(len(points), n_cells) cell masses and (len(points),) completion masses of
        N(points - mu, sig^2)."""
        pts = np.atleast_1d(np.asarray(points, dtype=float))
        z = (self.edges[None, :] - (pts[:, None] - self.mu)) / self.sig
        F = ndtr(z)                                              # P(next <= edge)
        M = F[:, 1:] - F[:, :-1]
        M[:, -1] += 1.0 - F[:, -1]
        return M, F[:, 0]

    def cell_of(self, h):
        return np.clip(np.searchsorted(self.edges, np.asarray(h, dtype=float), side='left') - 1,
                       0, len(self.cen) - 1)


def progress_pmf(mu_dt: float, sig_sdt: float, h0: float = 1.0, horizon: int = 400,
                 n_cells: int | None = None) -> np.ndarray:
    """``f`` of length ``horizon + 1``: f[m] = P(tau = m) for m = 1..horizon, f[0] = 0.
    The tail P(tau > horizon) = 1 - f.sum()."""
    H = int(horizon)
    f = np.zeros(H + 1)
    mu, sig, h0 = float(mu_dt), float(sig_sdt), float(h0)
    if h0 <= 0.0:
        raise ValueError('progress_pmf needs remaining work h0 > 0')
    if sig <= 0.0:
        m = deterministic_duration(mu, h0)
        if m <= H:
            f[m] = 1.0
        return f
    ker = ProgressKernel(mu, sig, h0, n_cells)
    M0, c0 = ker.push([h0])
    f[1] = c0[0]
    w = M0[0]
    if H >= 2:
        T, c = ker.push(ker.cen)
        for m in range(2, H + 1):
            f[m] = w @ c
            w = w @ T
    return f


def duration_stats(f: np.ndarray) -> tuple[float, float, float]:
    """(mean, CV, tail mass beyond the pmf's horizon) of tau."""
    m = np.arange(len(f))
    tail = max(0.0, 1.0 - float(f.sum()))
    p = f / max(float(f.sum()), 1e-300)
    mean = float((m * p).sum())
    sd = float(np.sqrt(max(((m - mean) ** 2 * p).sum(), 0.0)))
    return mean, sd / mean, tail


def calibrate(target_mean: float, target_cv: float, horizon: int | None = None):
    """(mu_dt, sig_sdt) whose discrete-time duration has E[tau] = target_mean and
    CV[tau] = target_cv (joint fit, like the D19 lifespan calibration). Starts from the
    continuous inverse-Gaussian values mu = 1/mean, sig = cv * sqrt(mu)."""
    D, cv = float(target_mean), float(target_cv)
    if cv <= 0.0:
        raise ValueError('calibrate is for cv > 0; cv = 0 is the sigma = 0 instance')
    H = int(horizon or max(60, 12 * D))

    def resid(x):
        mu, sig = np.exp(x)
        mean, c, _ = duration_stats(progress_pmf(mu, sig, 1.0, H))
        return [mean / D - 1.0, c / cv - 1.0]

    best = None
    for shift in (0.0, 0.5, -0.5):
        mu0 = 1.0 / (D - 0.5 + shift)
        x, info, ok, _ = fsolve(resid, [np.log(mu0), np.log(cv * np.sqrt(mu0))],
                                full_output=True, xtol=1e-10)
        err = float(np.max(np.abs(info['fvec'])))
        if best is None or err < best[1]:
            best = (x, err)
        if ok == 1 and err < 1e-6:
            break
    x, err = best
    if err > 1e-4:
        raise RuntimeError(f'calibrate({D}, {cv}) did not converge (max rel. residual {err:.2e})')
    mu, sig = np.exp(x)
    return float(mu), float(sig)


# ---------------------------------------------------------------------------
# Project-indexed progress noise (synthesis paper D30, 2026-10-26)
# ---------------------------------------------------------------------------
# 'calendar' (default): the env's per-epoch eps drives the progress of whatever renovation
# runs in that epoch, so a renovation's duration depends on its start epoch and a
# clairvoyant can pick fast start windows. 'project': the k-th renovation of asset i
# draws step j's increment from its own stream keyed (phase, seed, episode, i, k), so
# each project has one duration whenever it starts. The law of every non-anticipative
# policy's cost is the same under both; only perfect-information solves differ.
# The calendar eps is still drawn every epoch (degradation draws stay aligned).

PROJECT_NOISE_LEN = 512          # steps per project stream (durations are ~10 epochs)


class ProgressNoiseSource:
    """Lazy per-(asset, project) progress streams of one episode. ``[:, i]`` gives
    asset i's view (the clairvoyant's per-asset eps column); ``tracker()`` gives the
    joint per-epoch draw that ``InfraEnv.step`` uses."""

    def __init__(self, phase: str, seed: int, episode_idx: int, n_assets: int):
        self.key = (str(phase), int(seed), int(episode_idx))
        self.n_assets = int(n_assets)
        self._banks: dict = {}

    def bank(self, i: int, k: int) -> np.ndarray:
        kk = (int(i), int(k))
        b = self._banks.get(kk)
        if b is None:
            from env.noise import keyed_philox
            b = keyed_philox('progress', *self.key, kk[0], kk[1]).standard_normal(PROJECT_NOISE_LEN)
            self._banks[kk] = b
        return b

    def __getitem__(self, idx):
        if not (isinstance(idx, tuple) and len(idx) == 2 and idx[0] == slice(None)):
            raise TypeError('ProgressNoiseSource supports only [:, i]')
        return AssetProgressNoise(self, int(idx[1]))

    def tracker(self) -> 'ProgressTracker':
        return ProgressTracker(self)


class AssetProgressNoise:
    """Asset i's project streams: ``bank(k)``, the realised duration of project k,
    and fresh cursors for pathwise replay."""

    def __init__(self, src: ProgressNoiseSource, i: int):
        self.src, self.i = src, int(i)
        self._dur: dict = {}

    def bank(self, k: int) -> np.ndarray:
        return self.src.bank(self.i, k)

    def duration(self, k: int, mu_dt: float, sig_sdt: float) -> int:
        """Transitions until project k completes (env arithmetic from h = 1)."""
        key = (int(k), float(mu_dt), float(sig_sdt))
        m = self._dur.get(key)
        if m is None:
            b = self.bank(k)
            h = 1.0
            for j in range(PROJECT_NOISE_LEN):
                h = h - mu_dt + sig_sdt * b[j]
                if h <= 0.0:
                    m = j + 1
                    break
            else:
                raise RuntimeError(f'project {k} of asset {self.i} exceeds {PROJECT_NOISE_LEN} steps')
            self._dur[key] = m
        return m

    def cursor(self) -> 'ProgressCursor':
        return ProgressCursor(self)


class ProgressCursor:
    """Walks one asset's projects along a trajectory: ``eps(h, starting)`` before each
    epoch's transition, with ``h`` the pre-decision remaining work and ``starting`` True
    when the epoch's executed action is a renovation start."""

    def __init__(self, noise: AssetProgressNoise):
        self.noise = noise
        self.k = -1          # index of the current/last project
        self.j = 0           # next step within it

    def eps(self, h: float, starting: bool) -> float:
        if starting:
            self.k += 1
            self.j = 0
        elif not h > 0.0:
            return 0.0       # free asset: progress noise unused
        e = float(self.noise.bank(self.k)[self.j])
        self.j += 1
        return e


class ProgressTracker:
    """Joint form of ``ProgressCursor`` for ``InfraEnv.step``: replaces the calendar
    eps of every asset under renovation after the decision (``h_post > 0``)."""

    def __init__(self, src: ProgressNoiseSource):
        n = src.n_assets
        self.cursors = [ProgressCursor(AssetProgressNoise(src, i)) for i in range(n)]

    def draw(self, h_pre: np.ndarray, h_post: np.ndarray, eps_cal: np.ndarray) -> np.ndarray:
        eps = np.array(eps_cal, dtype=float, copy=True)
        for i in np.flatnonzero(np.asarray(h_post) > 0.0):
            eps[i] = self.cursors[i].eps(float(h_pre[i]), not float(h_pre[i]) > 0.0)
        return eps
