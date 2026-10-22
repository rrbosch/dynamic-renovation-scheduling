"""Re-optimization policy helpers for the GA planner (REOPT_DESIGN.md; synthesis D20).

Event trigger (user directive, 2026-09-28): re-optimize whenever an asset that is
*not under renovation* and whose condition is at or above ``theta`` gets worse,
"worse" meaning that its condition crosses a band boundary (band width ``band``;
1/K for the Markov twins, the twin's 1/K for the Gamma instances). The crossing
into failure (d >= 1) counts. Optionally (``lead`` > 0) an asset whose current
plan already renovates it within ``lead`` epochs does not trigger — re-planning
for it would change nothing.

Trigger-rate formula (validated in REOPT_DESIGN.md §3.1): under a reactive
policy each asset produces ``K - ceil(theta*K)`` crossings per cycle of
``L + D`` epochs, so P(trigger in an epoch) ≈ 1 - exp(-N (K - ceil(theta K)) / (L + D)).
The event policy budgets its rounds from the expected number of *future*
rounds, ``(H - t) * p_hat``, with ``p_hat`` the formula shrunk toward the
empirically observed trigger rate.

Nervousness (Sridharan et al. 1987): fraction of planned non-none actions in
the next ``window`` epochs that a re-optimization changed.
"""
from __future__ import annotations

import numpy as np

from env.mdp import InfraEnv

_NONE = InfraEnv.ACTION_NONE
_RENOVATE = InfraEnv.ACTION_RENOVATE


def event_band(cfg, band: float) -> float:
    """Resolve the band width: ``band`` if > 0, else 1/markov_n_states of the env config."""
    if band and band > 0.0:
        return float(band)
    K = int(getattr(cfg, 'markov_n_states', 0) or 0)
    if K <= 0:
        raise ValueError("reopt_event_band must be set (> 0) for this instance")
    return 1.0 / K


def event_fired(prev_d, prev_h, cur_d, cur_h, theta: float, band: float,
                plan_rows=None, lead: int = 0) -> np.ndarray:
    """Boolean mask (N,) of assets that fired the event between two observed states.

    Conditions: free in both states (h == 0), ``theta <= prev_d < 1``, and the
    condition crossed a band boundary (floor(d/band) increased; reaching 1 counts).
    ``plan_rows`` (lead, N) — the plan's next ``lead`` rows — suppresses assets the
    plan renovates within ``lead`` epochs.
    """
    prev_d = np.asarray(prev_d, float); cur_d = np.asarray(cur_d, float)
    free = (np.asarray(prev_h, float) == 0.0) & (np.asarray(cur_h, float) == 0.0)
    eligible = free & (prev_d >= theta) & (prev_d < 1.0)
    worse = np.floor(cur_d / band + 1e-9) > np.floor(prev_d / band + 1e-9)
    fired = eligible & worse
    if lead > 0 and plan_rows is not None and len(plan_rows) > 0:
        soon = (np.asarray(plan_rows[:lead]) == _RENOVATE).any(axis=0)
        fired &= ~soon
    return fired


def trigger_rate_formula(cfg, band: float, theta: float) -> float:
    """P(at least one trigger in an epoch) under a reactive policy (REOPT_DESIGN.md §3.1)."""
    N = int(cfg.n_assets)
    K = int(round(1.0 / band))
    n_theta = K - int(np.ceil(theta * K - 1e-9))
    if n_theta <= 0:
        return 0.0
    e_fail = np.asarray(cfg.beta, float) / np.asarray(cfg.alpha0, float)
    L = float(np.mean(e_fail)) / float(cfg.dt)
    mu = np.broadcast_to(np.asarray(cfg.mu_h, float), (N,))
    D = float(np.mean(1.0 / (mu * float(cfg.dt))))
    return float(1.0 - np.exp(-N * n_theta / (L + D)))


def shrunk_rate(n_trigger_epochs: int, epochs_observed: int, prior_p: float,
                prior_weight: float) -> float:
    """Empirical trigger rate shrunk toward the formula's prior."""
    return (n_trigger_epochs + prior_weight * prior_p) / max(epochs_observed + prior_weight, 1e-9)


def expected_event_rounds(t: int, horizon: int, p_hat: float) -> list[int]:
    """Pseudo-epochs of the rounds still expected from an event policy, ``t`` first:
    round((H - t) * p_hat) rounds spread evenly over the remaining horizon."""
    remaining = max(int(horizon) - int(t), 0)
    count = max(1, int(round(remaining * max(p_hat, 0.0))))
    if count == 1 or remaining <= 1:
        return [int(t)]
    return [int(t) + int(round(remaining * k / count)) for k in range(count)]


def nervousness(old_rows, new_rows) -> float:
    """Fraction of planned (non-none) actions changed between two aligned plan windows."""
    old = np.asarray(old_rows); new = np.asarray(new_rows)
    n = min(len(old), len(new))
    if n == 0:
        return 0.0
    old, new = old[:n], new[:n]
    planned = (old != _NONE) | (new != _NONE)
    if not planned.any():
        return 0.0
    return float(((old != new) & planned).sum() / planned.sum())
