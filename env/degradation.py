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
) -> np.ndarray:
    """
    Vectorized Gamma increment over N assets via inverse-CDF of given uniforms.

    u: (N,) uniforms in [0, 1) — the shared random quantiles.
    restrict_degrad_multiplier: fraction of alpha0 active under load restriction.
      0.5 = rate halved, 1.0 = no effect, 0.0 = degradation fully stopped.

    Returns updated d, shape (N,).
    """
    alpha = (1.0 - (1.0 - restrict_degrad_multiplier) * ell) * alpha0
    a = alpha * dt
    # gammaincinv(a, u) is the inverse regularized lower incomplete gamma:
    # a standard Gamma(shape=a, scale=1) variate at quantile u. Scale by 1/beta.
    delta = gammaincinv(np.maximum(a, 1e-12), u) / beta
    delta = np.where(a > 0.0, delta, 0.0)   # a==0 (degradation stopped) -> no increment
    return np.minimum(1.0, d + delta)


def wiener_step(
    h: np.ndarray,
    mu_h: float | np.ndarray,
    sigma_h: float | np.ndarray,
    dt: float,
    eps: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Wiener step over N assets using given standard-normal draws.

    eps: (N,) standard normal draws — the shared random increments.
    Only advances assets where h > 0 (under active renovation).
    Returns updated h, shape (N,).
    """
    under_renovation = h > 0
    h_new = h - mu_h * dt + sigma_h * np.sqrt(dt) * eps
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
) -> np.ndarray:
    """Advance-one-state Markov deterioration chain on a 1/n_states grid.

    Classic discrete-state MR&R deterioration model: each epoch the asset
    advances one condition state (d += 1/n_states) with probability p_i, else
    stays. p_i is matched to the Gamma parameterization's expected lifespan
    e_fail_i = beta_i/alpha0_i so instances can switch dynamics without
    re-deriving parameters:

        E[pristine -> failure] = n_states / p_i epochs  =  e_fail_i / dt
        =>  p_i = n_states * dt / e_fail_i

    Restriction scales p by the same retained fraction as the Gamma rate.
    Consumes the same uniforms `u` as gamma_step (CRN-compatible: shared u maps
    to the same quantile decision across candidate actions). Lifespans are
    Negative-Binomial (sum of n_states geometrics), CV = sqrt((1-p)/(n_states*p))
    -- for sf20-like values (p ~ 0.18, K=10) CV ~ 0.68: markedly noisier than
    the calibrated Gamma regime, which is the point of the variant.
    """
    e_fail = beta / alpha0
    p = n_states * dt / e_fail
    p = (1.0 - (1.0 - restrict_degrad_multiplier) * ell) * p
    advance = u < np.minimum(p, 1.0)
    d_new = np.minimum(1.0, d + advance * (1.0 / n_states))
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
