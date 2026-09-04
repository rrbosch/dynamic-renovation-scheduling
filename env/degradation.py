"""Stochastic degradation and renovation progress models.

Both steps consume *externally supplied* noise rather than drawing from an rng.
This makes the stochastic transition a pure function of (state, noise), which is
what enables common random numbers (CRN) across candidate actions in rollouts:
callers generate the noise once (from an rng for the real environment, or from a
state/seed-derived key for rollouts) and reuse it across all candidates.

The Gamma increment uses the inverse-CDF transform `gammaincinv(alpha*dt, u)/beta`
so that a shared uniform `u` maps to the same quantile regardless of the (action-
dependent) shape parameter. This is exact CRN and, unlike rejection sampling,
consumes a fixed amount of randomness per asset.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaincinv, ndtr


def gamma_step(
    d: np.ndarray,
    alpha0: np.ndarray,
    beta: np.ndarray,
    ell: np.ndarray,
    dt: float,
    u: np.ndarray,
    restrict_degrad_multiplier: float = 0.5,
    det_blend: float = 0.0,
) -> np.ndarray:
    """
    Vectorized Gamma increment over N assets via inverse-CDF of given uniforms.

    u: (N,) uniforms in [0, 1) — the shared random quantiles.
    restrict_degrad_multiplier: fraction of alpha0 active under load restriction.
      0.5 = rate halved, 1.0 = no effect, 0.0 = degradation fully stopped.
    det_blend: semi-deterministic blend weight (W8 CV curriculum): the applied
      increment is det_blend * E[increment] + (1 - det_blend) * sampled, with
      E = a/beta computed from the SAME restriction-scaled shape (so restriction
      still halves the mean rate at det_blend=1). 0.0 (default) = fully
      stochastic — bit-identical to the historical transition. The raw
      increment is blended BEFORE the clamp; u is consumed regardless of
      det_blend so the CRN stream position is blend-independent.

    Returns updated d, shape (N,).
    """
    alpha = (1.0 - (1.0 - restrict_degrad_multiplier) * ell) * alpha0
    a = alpha * dt
    # gammaincinv(a, u) is the inverse regularized lower incomplete gamma:
    # a standard Gamma(shape=a, scale=1) variate at quantile u. Scale by 1/beta.
    delta = gammaincinv(np.maximum(a, 1e-12), u) / beta
    delta = np.where(a > 0.0, delta, 0.0)   # a==0 (degradation stopped) -> no increment
    if det_blend > 0.0:
        delta = det_blend * (a / beta) + (1.0 - det_blend) * delta
    return np.minimum(1.0, d + delta)


def wiener_step(
    h: np.ndarray,
    mu_h: float | np.ndarray,
    sigma_h: float | np.ndarray,
    dt: float,
    eps: np.ndarray,
    det_blend: float = 0.0,
) -> np.ndarray:
    """
    Vectorized Wiener step over N assets using given standard-normal draws.

    eps: (N,) standard normal draws — the shared random increments.
    Only advances assets where h > 0 (under active renovation).
    det_blend (W8 CV curriculum) scales the DIFFUSION by (1 - det_blend); the
    drift is the mean, so the blend is mean-preserving and det_blend=1 equals
    the sigma_h=0 deterministic path. Default 0.0 = unchanged behavior.
    Returns updated h, shape (N,).
    """
    under_renovation = h > 0
    h_new = h - mu_h * dt + (1.0 - det_blend) * sigma_h * np.sqrt(dt) * eps
    return np.where(under_renovation, h_new, h)


# ---------------------------------------------------------------------------
# Discrete Markov dynamics (instance-level `dynamics: "markov"`)
# ---------------------------------------------------------------------------

def markov_degrade_step(
    d: np.ndarray,
    alpha0: np.ndarray,
    beta: np.ndarray,
    ell: np.ndarray,
    dt: float,
    u: np.ndarray,
    restrict_degrad_multiplier: float = 0.5,
    n_states: int = 10,
    hazard: str = 'uniform',
    det_blend: float = 0.0,
) -> np.ndarray:
    """Advance-one-state Markov deterioration chain on a 1/n_states grid.

    det_blend (W8 CV curriculum): the applied increment is the convex blend
    det_blend * min(p,1)/K + (1-det_blend) * advance/K — the discrete analogue
    of gamma_step's mean blend (lifespan-preserving at every det_blend). At
    det_blend > 0 fractional increments push d OFF the 1/K grid during blended
    TRAINING episodes (accepted: episodes reset from d_init, evaluation always
    runs at det_blend=0); the escalating hazard then uses the ANALYTIC
    continuation p(d) = x * 2^min(d*K, K-1) — doubling per stage, equal to the
    tier ladder at grid points, smooth between them. det_blend=0 (default) is
    bit-identical to the historical chain (tier lookup y = round(d*K)); u is
    consumed regardless, keeping the CRN stream position blend-independent.

    Classic discrete-state MR&R deterioration model: each epoch the asset
    advances one condition state (d += 1/n_states) with probability p, else
    stays. p is matched to the Gamma parameterization's expected lifespan
    e_fail_i = beta_i/alpha0_i so instances can switch dynamics without
    re-deriving parameters. Two hazard shapes:

    hazard='uniform' — the same p in every state:
        E[pristine -> failure] = n_states / p epochs  =  e_fail_i / dt
        =>  p_i = n_states * dt / e_fail_i
        Lifespans are Negative-Binomial (sum of n_states geometrics),
        CV = sqrt((1-p)/(n_states*p)) — for sf20-like values (p ~ 0.18, K=10)
        CV ~ 0.68: markedly noisier than the calibrated Gamma regime.

    hazard='escalating' (Exp-3, W8) — the transition probability DOUBLES with
    the state index: p(y) = x * 2^y for y = 0..K-1 (with K=4: x/2x/4x/8x).
    Calibration to the same expected lifespan:
        E[life] = dt * sum_y 1/(x*2^y) = dt/x * (2 - 2^(1-K))
        =>  x_i = (2 - 2^(1-K)) * dt / e_fail_i
    Early states dominate the lifetime (worn assets decay fast), giving a
    concave mean condition path. Note the lifespan CV is HIGHER than the
    uniform chain's at equal K (K=4: 0.59 vs 0.46): the slow first state is a
    single high-variance geometric, where the uniform chain averages four.

    Restriction scales p by the same retained fraction as the Gamma rate.
    Consumes the same uniforms `u` as gamma_step (CRN-compatible: shared u maps
    to the same quantile decision across candidate actions).
    """
    e_fail = beta / alpha0
    if hazard == 'uniform':
        p = n_states * dt / e_fail
    elif hazard == 'escalating':
        x = (2.0 - 2.0 ** (1 - n_states)) * dt / e_fail
        if det_blend > 0.0:
            # Blended trajectories live off the 1/K grid: use the ANALYTIC
            # continuation of the doubling ladder (user, 2026-09-04),
            # p(d) = x * 2^(d*K) — doubling per stage, so the exponent is
            # d*K; equals the tier ladder exactly at grid points and is
            # smooth between them. Exponent capped at the last pre-failure
            # state (mirror of the tier clip below).
            p = x * 2.0 ** np.minimum(d * n_states, n_states - 1)
        else:
            # current state index from the condition grid (d_init off-grid
            # rounds to the nearest state; failed assets are handled by the
            # advance clamp)
            y = np.clip(np.round(d * n_states), 0, n_states - 1)
            p = x * 2.0 ** y
    else:
        raise ValueError(f"unknown markov hazard {hazard!r} "
                         f"(expected 'uniform' | 'escalating')")
    p = (1.0 - (1.0 - restrict_degrad_multiplier) * ell) * p
    pc = np.minimum(p, 1.0)
    advance = u < pc
    if det_blend > 0.0:
        inc = (det_blend * pc + (1.0 - det_blend) * advance) * (1.0 / n_states)
    else:
        inc = advance * (1.0 / n_states)
    d_new = np.minimum(1.0, d + inc)
    # Snap to the absorbing state within float tolerance: 1/n_states summed
    # n_states times lands at 0.999... < 1.0, which would silently demand an
    # extra transition (+1/p epochs of lifespan, ~+10% at sf20 values).
    return np.where(d_new >= 1.0 - 1e-9, 1.0, d_new)


def markov_renovation_step(
    h: np.ndarray,
    mu_h: float | np.ndarray,
    dt: float,
    eps: np.ndarray,
) -> np.ndarray:
    """Geometric (memoryless) renovation completion.

    Each epoch an active renovation (h > 0) completes with probability
    q_i = mu_h_i * dt, matching the Wiener drift's expected duration
    E[duration] = 1/mu_h years. h carries no progress signal in this mode: it
    stays at its start value until the completion draw sets it to 0 (the
    env's completion handling, d <- 0 etc., is shared with the Wiener path).
    Consumes the same standard-normal draws as wiener_step, mapped to uniforms
    via the normal CDF so CRN quantile alignment is preserved.
    """
    under_renovation = h > 0
    q = np.minimum(np.asarray(mu_h) * dt, 1.0)
    complete = ndtr(eps) < q
    return np.where(under_renovation & complete, 0.0, h)
