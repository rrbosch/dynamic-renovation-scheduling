"""Per-asset coordinate descent — plan-improvement step for the GA planner
(user directives 2026-10-14 and 2026-10-18; DESIGN.md "Coordinate descent").

Loop through the assets; for each asset re-solve its whole action column over the
remaining horizon with a per-asset DP while every other column stays fixed; accept the
new column only if the PLAN's true fitness improves; stop when a full pass accepts
nothing (or at the sweep cap / when ``stop()`` says the budget is gone).

Two layers, deliberately separated:

* **Proposals.** ``'analytical'`` (default): the renovate-only column that minimises the
  asset's EXPECTED cost under the belief given the others' closure classes
  (analytical_dp.AnalyticalProposer — exact per-asset risk, O(H²)). ``'ce'``: the
  certainty-equivalent DP (clairvoyant.perasset_dp) on one noise column per entry of
  ``noises`` (all four actions, but optimal for one path only — on converged plans it
  found 0.0–0.4 % where a GA round found 6.8 %, 2026-10-18). ``'both'``: the union.
  Travel inside the DPs is priced with the cheap lookups (seed.asset_penalty_lut:
  cached exact pattern values, else F1 / the surrogate) — never a fresh TAP solve.
* **Acceptance** on the true objective: the caller's ``evaluate`` scores the candidate
  genomes (the plan with column i replaced) in one batch — belief / replayed cost with
  exact travel at the search fidelity; the best replaces the incumbent only if it beats
  it by ``tol`` (relative). The step is monotone in the fitness the GA optimises.

Two orders:

* **CD** (``greedy=False``): Gauss–Seidel over a fresh random permutation per sweep.
* **GCD, greedy coordinate descent** (``greedy=True``): assets sorted by ``order``
  ('degradation': worst condition first, failed assets first, assets under renovation
  last; 'intervention': earliest planned intervention first), and as soon as one
  asset's column is accepted the pass restarts from the top of the (re-sorted) list —
  the assets ahead of it get their best response to the new column before anything
  else moves. Converged when a full pass accepts nothing.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from agents.clairvoyant import _asset_params, perasset_dp
from agents.ga.analytical_dp import AnalyticalProposer
from agents.ga.seed import closure_context, context_lut
from agents.ga.simulate import closure_trajectory

_NONE = 0


@dataclass
class CDResult:
    genome: np.ndarray          # (H, N) uint8 — the (possibly) improved plan
    fitness: float
    fitness_before: float
    sweeps: int                 # passes started (a greedy restart starts a new pass)
    accepted: int               # accepted column replacements
    proposals: int              # candidate genomes evaluated
    converged: bool             # a full pass accepted nothing
    lut_exact_solves: int       # exact TAP solves spent on the DP lookups ('exact' only)
    seconds: float


def asset_order(root, genome: np.ndarray, order: str, rng: np.random.Generator) -> np.ndarray:
    """Visit order of the assets for one pass."""
    N = genome.shape[1]
    if order == 'random':
        return rng.permutation(N)
    d = np.asarray(root.d, float); h = np.asarray(root.h, float)
    if order == 'degradation':
        key = np.where(h > 0.0, -1.0, d)                    # under renovation: last
        return np.argsort(-key, kind='stable')
    if order == 'intervention':
        H = genome.shape[0]
        first = np.array([int(np.argmax(genome[:, i] != _NONE)) if (genome[:, i] != _NONE).any() else H
                          for i in range(N)], dtype=float)
        first = np.where(h > 0.0, H + 1.0, first)
        return np.lexsort((-d, first))                      # earliest first; ties: worst condition first
    raise ValueError(f"order must be 'random', 'degradation' or 'intervention', got {order!r}")


def coordinate_descent(
    env, root, genome: np.ndarray,
    noises: list[tuple[np.ndarray, np.ndarray]],
    cache, f1,
    evaluate: Callable[[list[np.ndarray]], list[float]],
    rng: np.random.Generator, *,
    fitness: float | None = None,
    max_sweeps: int = 1, lookup: str = 'f1',
    n_grid: int = 64, nf_max: int = 12,
    tol: float = 1e-6, stop: Callable[[], bool] | None = None,
    proposals: str = 'analytical', greedy: bool = False, order: str = 'random',
    stall_seconds: float = 0.0, gate_mape: float = 0.25, memo: dict | None = None,
) -> CDResult:
    """Improve ``genome`` (H, N) from ``root`` by per-asset coordinate descent.

    ``noises``: (u, eps) columns (H, N) the CE DPs plan against (used by proposals
    'ce' / 'both'; may be empty for 'analytical'). ``evaluate(genomes) -> fitnesses`` is the
    batched true objective. ``fitness``: the incumbent's fitness if known. ``stop()``:
    budget check, polled before every asset. ``max_sweeps``: cap on passes (for the
    greedy variant every restart opens a new pass, so the cap is ``max_sweeps * N``).
    ``stall_seconds`` > 0: also stop once no column has been accepted for that long
    (the method-independent convergence rule; ``converged`` is then False).
    ``memo``: proposal memo shared across calls within a round (memetic GA, 2026-10-20):
    key = (asset, the OTHER columns' closure classes) -> proposed columns; an asset whose
    context is unchanged reuses its proposals instead of re-pricing the LUT and re-solving
    the DP (Hart's "no redundant local search on the same solution").
    """
    t_start = time.monotonic()
    if max_sweeps <= 0:
        raise ValueError("max_sweeps must be >= 1")
    if proposals not in ('analytical', 'ce', 'both'):
        raise ValueError(f"proposals must be 'analytical', 'ce' or 'both', got {proposals!r}")
    if proposals in ('ce', 'both') and not noises:
        raise ValueError("CE proposals need at least one noise path")
    cfg = env.config
    N = int(cfg.n_assets)
    X = np.ascontiguousarray(genome, dtype=np.uint8).copy()
    H = X.shape[0]
    fit = float(evaluate([X])[0]) if fitness is None else float(fitness)
    fit0 = fit
    if noises:
        u0, eps0 = noises[0]
    else:                                    # classes depend on the genome and h/ell/r only
        u0, eps0 = np.full((H, N), 0.5), np.zeros((H, N))
    kappa = closure_context(env, root, X, u0, eps0)    # (H, N) or (H, N, 3) marginals (D29)
    params = [_asset_params(cfg, i) for i in range(N)] if proposals in ('ce', 'both') else None
    proposer = AnalyticalProposer(cfg, root, H) if proposals in ('analytical', 'both') else None
    sweeps = accepted = n_prop = lut_solves = 0
    converged = False
    t_change = time.monotonic()
    pass_cap = int(max_sweeps) * (N if greedy else 1)

    def proposals_for(i: int) -> list:
        nonlocal lut_solves
        key = None
        if memo is not None:
            ctx = kappa.copy(); ctx[:, i] = 0
            key = (int(i), ctx.tobytes())
            hit = memo.get(key)
            if hit is not None:
                return hit
        lut, st = context_lut(kappa, i, cache, f1, lookup, gate_mape)
        lut_solves += st['exact_solves']
        cols = []
        if proposer is not None:
            cols.append(proposer.column(i, lut))
        if params is not None:
            for u, eps in noises:
                cols.append(perasset_dp(
                    params[i], float(root.d[i]), u[:, i], eps[:, i], H, cfg.gamma,
                    travel_penalty=lut, n_grid=n_grid, nf_max=nf_max,
                    h0=float(root.h[i]), ell0=float(root.ell[i]),
                    r0=float(root.r[i]), nf0=float(root.n_fail[i])).astype(np.uint8))
        if key is not None:
            memo[key] = cols
        return cols

    def candidates_for(i: int):
        cands, seen = [], {X[:, i].tobytes()}
        for col in proposals_for(i):
            key = col.tobytes()
            if key in seen:
                continue
            seen.add(key)
            Y = X.copy(); Y[:, i] = col
            cands.append(Y)
        return cands

    def try_asset(i: int) -> bool:
        nonlocal X, fit, kappa, accepted, n_prop
        cands = candidates_for(i)
        if not cands:
            return False
        fits = [float(f) for f in evaluate(cands)]
        n_prop += len(cands)
        j = int(np.argmin(fits))
        if fits[j] < fit - tol * max(1.0, abs(fit)):
            nonlocal_t_change[0] = time.monotonic()
            X, fit = cands[j], fits[j]
            accepted += 1
            kappa = closure_context(env, root, X, u0, eps0)
            return True
        return False

    nonlocal_t_change = [t_change]

    def result(conv: bool) -> CDResult:
        return CDResult(X, fit, fit0, sweeps, accepted, n_prop, conv, lut_solves,
                        time.monotonic() - t_start)

    while sweeps < pass_cap:
        sweeps += 1
        acc_pass = 0
        for i in asset_order(root, X, order, rng):
            if stop is not None and stop():
                return result(False)
            if stall_seconds and time.monotonic() - nonlocal_t_change[0] >= stall_seconds:
                return result(False)                  # no accepted change for stall_seconds
            if try_asset(int(i)):
                acc_pass += 1
                if greedy:
                    break                                 # restart the pass from the top
        if acc_pass == 0:
            converged = True
            break
    return result(converged)
