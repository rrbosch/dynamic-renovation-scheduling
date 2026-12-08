"""Analytical (expected-cost) evaluation of intended plans — ``mode='analytical'``
(named ``belief`` until 2026-10-18; the alias is still accepted).

Built for the static-vs-dynamic synthesis paper (its ``decisions.md`` D13–D15):
the static GA evaluates a fixed intent plan by propagating the *belief* over
each asset's hidden condition analytically instead of averaging sampled
scenarios (SAA). Derivation and rationale: agents/ga/ANALYTICAL_DESIGN.md.

Deterministic renovation durations (every effective sigma_h == 0; markov twins
then use the deterministic-drift completion) run the code below. Random durations
(D29) dispatch to agents/ga/analytical_random.py. For a fixed plan
from a known root state this makes

* the executed actions, the (h, ell, r) trajectory and hence the closure
  pattern kappa_t DETERMINISTIC (feasibility never depends on d): travel and
  construction costs are exact with one pattern per epoch (weights gamma^k) —
  the clairvoyant mode's deterministic-fitness contract, which PLBE was
  written for;
* only the risk term random, through the hidden condition d. Within a
  *segment* (root -> first reset; between resets = renovation completion or
  repair) d is monotone, so failure is absorbing and

      R_k := E[nf_k * 1{failed_k}] = sum_{j=s+1}^{k} P(d_j >= d_fail) + carry,

  with carry = R_s * P(failed at s+1 | failed at s, repaired at s) for a
  repair-started segment (exact for d_fail = 1, where every failed pre-repair
  condition equals 1), carry = nf_root for the observed root, 0 after a
  completion. The epoch's risk is risk_base * L * dt * R_k.

Gamma family: the segment belief is a mixture of atoms x_q (a point mass at
the segment-start condition; after a repair the binned post-repair law) plus
the accumulated shape A = sum over the segment's epochs of alpha_i(ell)*dt —
the (tau, tau^ell) sufficient statistic. Under the curriculum blend
det_blend = 1 - alpha the increment sum is alpha*Gamma(A, beta) +
(1-alpha)*A/beta, so P(d_j >= d_fail) is one regularised incomplete-gamma
call. A repair maps the segment law to M bins on (0, 1-delta) with exact bin
masses and conditional-mean locations plus point masses at 0 and 1-delta:
exact for alpha = 0, an M-bin quadrature otherwise (no repair can follow
within the cycle, so the bins are never re-binned).

Markov family (det_blend = 0 only): the belief is a probability vector on the
asset's exact reachable condition set (agents.clairvoyant._markov_grid),
propagated by the chain's transition matrix — exact.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammainc, gammaincc

from env.mdp import InfraEnv, State
from agents.clairvoyant import _asset_params, _markov_grid, _markov_pc, _nearest_bins
from agents.ga.patterns import PatternTable
from agents.ga.scenarios import Dynamics
from agents.ga.simulate import SimResult

_NONE = InfraEnv.ACTION_NONE
_REPAIR = InfraEnv.ACTION_REPAIR
_RENOVATE = InfraEnv.ACTION_RENOVATE
_RESTRICT = InfraEnv.ACTION_RESTRICT


def check_analytical_preconditions(cfg) -> None:
    """Raise unless the EnvConfig admits the analytic evaluation. Random renovation
    durations (any sigma_h > 0) are evaluated by agents/ga/analytical_random.py
    (synthesis paper D29; before 2026-10-26 they were rejected, D15)."""
    blend = float(getattr(cfg, 'det_blend', 0.0))
    if str(getattr(cfg, 'dynamics', 'gamma_wiener')) == 'markov' and blend != 0.0:
        raise NotImplementedError(
            "analytical mode: the blended (det_blend != 0) markov chain leaves the "
            "exact reachable grid; not supported yet (ANALYTICAL_DESIGN.md §7)")


# ---------------------------------------------------------------------------
# Gamma helpers (all vectorised, arrays >= 1-d)
# ---------------------------------------------------------------------------

def gamma_cdf(z, A, beta) -> np.ndarray:
    """P(Gamma(shape A, rate beta) <= z). 0 for z < 0; A == 0 is the point
    mass at 0 (P = 1 for z >= 0)."""
    z, A, beta = np.broadcast_arrays(np.asarray(z, float), np.asarray(A, float),
                                     np.asarray(beta, float))
    out = np.zeros(z.shape, dtype=float)
    zero = A <= 0.0
    out[zero & (z >= 0.0)] = 1.0
    pos = (~zero) & (z > 0.0)
    if pos.any():
        out[pos] = gammainc(A[pos], beta[pos] * z[pos])
    return out


def blended_exceed(gap, A, beta, alpha: float) -> np.ndarray:
    """P(S >= gap) for the segment increment sum
    S = alpha * Gamma(A, rate beta) + (1 - alpha) * A / beta."""
    gap, A, beta = np.broadcast_arrays(np.asarray(gap, float), np.asarray(A, float),
                                       np.asarray(beta, float))
    rem = gap - (1.0 - alpha) * A / beta
    out = np.where(rem <= 0.0, 1.0, 0.0)
    if alpha > 0.0:
        pos = (rem > 0.0) & (A > 0.0)
        if pos.any():
            out[pos] = gammaincc(A[pos], beta[pos] * rem[pos] / alpha)
    return out


def gamma_repair_atoms(x: np.ndarray, w: np.ndarray, A: np.ndarray, beta: np.ndarray,
                       alpha: float, delta: float, M: int):
    """Post-repair atoms for K (individual, asset) entries.

    ``x``, ``w``: (K, Q) segment-start atoms (Q == M + 2 slots); ``A``,
    ``beta``: (K,). The pre-repair condition is d_pre = min(1, x_q + D + alpha*G)
    with D = (1-alpha)*A/beta and G ~ Gamma(A, beta); the post-repair value is
    y = max(0, d_pre - delta). Returns (x_new, w_new), each (K, Q), laid out as
    [point mass at 0 | M bins on (0, 1-delta), located at their conditional
    means | point mass at 1-delta]. alpha == 0: each atom maps to its exact
    image (no binning).
    """
    K, Q = x.shape
    if Q != M + 2:
        raise ValueError(f"atom slots {Q} != M + 2 = {M + 2}")
    hi = 1.0 - delta
    D = (1.0 - alpha) * A / beta                                    # (K,)
    if alpha <= 0.0:
        y = np.maximum(0.0, np.minimum(1.0, x + D[:, None]) - delta)
        return y, w.copy()
    edges = np.linspace(0.0, hi, M + 1)                             # (M+1,)
    # Gamma thresholds per atom and edge: G = (edge + delta - x_q - D) / alpha
    g = (edges[None, None, :] + delta - x[:, :, None] - D[:, None, None]) / alpha
    Ab = np.broadcast_to(A[:, None, None], g.shape)
    bb = np.broadcast_to(beta[:, None, None], g.shape)
    F = gamma_cdf(g, Ab, bb)                                        # (K, Q, M+1)
    F1 = gamma_cdf(g, Ab + 1.0, bb)                                 # partial-mean identity
    mean_G = np.where(A > 0.0, A / beta, 0.0)                       # (K,)
    wq = w[:, :, None]
    mass0 = (w * F[..., 0]).sum(axis=1)                             # d_pre <= delta
    mass_hi = (w * (1.0 - F[..., -1])).sum(axis=1)                  # d_pre >= 1
    dF = np.diff(F, axis=2)                                         # (K, Q, M)
    dF1 = np.diff(F1, axis=2)
    bin_mass = (wq * dF).sum(axis=1)                                # (K, M)
    # E[y ; y in bin] = sum_q w_q [ (x_q + D - delta) dF + alpha * E[G] dF1 ]
    loc_num = (wq * ((x[:, :, None] + D[:, None, None] - delta) * dF
                     + alpha * mean_G[:, None, None] * dF1)).sum(axis=1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    loc = np.where(bin_mass > 1e-15, loc_num / np.maximum(bin_mass, 1e-300),
                   mid[None, :])
    loc = np.clip(loc, edges[None, :-1], edges[None, 1:])
    x_new = np.concatenate([np.zeros((K, 1)), loc, np.full((K, 1), hi)], axis=1)
    w_new = np.concatenate([mass0[:, None], bin_mass, mass_hi[:, None]], axis=1)
    w_new = np.maximum(w_new, 0.0)
    w_new /= np.maximum(w_new.sum(axis=1, keepdims=True), 1e-300)
    return x_new, w_new


# ---------------------------------------------------------------------------
# Markov tables
# ---------------------------------------------------------------------------

def _markov_tables(cfg, d_root: np.ndarray, d_fail: float, delta: float):
    """Per-asset exact reachable grids (padded to a common width) and the
    chain's operators: transition matrices per restriction flag, the repair
    map, the zero bin and the failed mask."""
    N = int(cfg.n_assets)
    params = [_asset_params(cfg, i) for i in range(N)]
    grids = [_markov_grid(params[i], float(d_root[i])) for i in range(N)]
    G = max(len(g) for g in grids)
    K = int(getattr(cfg, 'markov_n_states', 10))
    step = 1.0 / K
    M = np.zeros((2, N, G, G))
    Prep = np.zeros((N, G, G))
    zero_bin = np.zeros(N, dtype=int)
    failed = np.zeros((N, G), dtype=bool)
    for i, grid in enumerate(grids):
        n = len(grid)
        tgt = np.minimum(1.0, grid + step)
        tgt = np.where(tgt >= 1.0 - 1e-9, 1.0, tgt)
        ti = _nearest_bins(grid, tgt)
        for e in (0, 1):
            pc = np.asarray(_markov_pc(params[i], grid, float(e)), dtype=float)
            for g in range(n):
                M[e, i, g, ti[g]] += pc[g]
                M[e, i, g, g] += 1.0 - pc[g]
        ri = _nearest_bins(grid, np.maximum(0.0, grid - delta))
        Prep[i, np.arange(n), ri] = 1.0
        zero_bin[i] = int(_nearest_bins(grid, [0.0])[0])
        failed[i, :n] = grid >= d_fail
        for g in range(n, G):                   # unreachable pads: absorbing, never failed
            M[:, i, g, g] = 1.0
            Prep[i, g, g] = 1.0
    root_bin = np.array([int(_nearest_bins(grids[i], [float(d_root[i])])[0])
                         for i in range(N)])
    return M, Prep, zero_bin, failed, root_bin


# ---------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------

def simulate_analytical(
    genomes: np.ndarray,
    root: State,
    cfg,
    table: PatternTable,
    f1_lut: tuple[np.ndarray, np.ndarray],
    repair_bins: int = 48,
    pattern_cap: int = 16,
    pattern_eps: float = 0.01,
) -> SimResult:
    """Expected discounted maint+risk, deterministic pattern weights and
    per-asset attribution of intended plans ``genomes`` (B, H, N) from ``root``.

    Same return contract as :func:`agents.ga.simulate.simulate_batch` with
    ``n_scen = 1`` (the result is an expectation, not a sample sum). The root's
    ``d`` is treated as observed (point-mass belief); ``root.n_fail`` seeds the
    failure counter.
    """
    check_analytical_preconditions(cfg)
    from agents.ga.analytical_random import durations_random, simulate_analytical_random
    if durations_random(cfg):
        return simulate_analytical_random(genomes, root, cfg, table, f1_lut, repair_bins,
                                          pattern_cap, pattern_eps)
    genomes = np.asarray(genomes)
    B, H, N = genomes.shape
    dyn = Dynamics.from_config(cfg)
    markov = dyn.kind == 'markov'
    alpha = 1.0 - float(getattr(cfg, 'det_blend', 0.0))
    ct_ren, ct_res = f1_lut

    c_ren = np.asarray(cfg.c_ren, dtype=float)
    c_rep = np.asarray(cfg.c_rep, dtype=float)
    # per-asset escalation base (RL decision #15) when the env provides it, else the scalar
    rate = cfg.risk_rate() if hasattr(cfg, 'risk_rate') else cfg.risk_base
    risk_unit = rate * np.asarray(cfg.asset_lengths_m, dtype=float) * cfg.dt
    allow_repair = bool(cfg.allow_repair)
    allow_restrict = bool(cfg.allow_restrict)
    d_fail = float(cfg.d_fail)
    delta = float(cfg.delta_repair)
    gamma = float(cfg.gamma)
    beta = np.asarray(dyn.beta, dtype=float)                         # (N,)
    mu_dt = np.asarray(dyn.mu_dt, dtype=float)                       # (N,)

    # Deterministic (observable) state, broadcast over individuals.
    h = np.broadcast_to(root.h, (B, N)).astype(float).copy()
    ell = np.broadcast_to(root.ell, (B, N)).astype(float).copy()
    r = np.broadcast_to(root.r, (B, N)).astype(float).copy()
    root_failed = (np.asarray(root.d) >= d_fail) & (np.asarray(root.h) == 0.0)
    R = np.broadcast_to(np.asarray(root.n_fail, float) * root_failed, (B, N)).copy()
    carry = R.copy()
    psum = np.zeros((B, N))

    if markov:
        Mtr, Prep, zero_bin, failed_g, root_bin = _markov_tables(cfg, root.d, d_fail, delta)
        G = Mtr.shape[-1]
        belief = np.zeros((B, N, G))
        belief[:, np.arange(N), root_bin] = 1.0
    else:
        Q = int(repair_bins) + 2
        x = np.zeros((B, N, Q))
        w = np.zeros((B, N, Q))
        x[:, :, 0] = np.asarray(root.d, float)[None, :]
        w[:, :, 0] = 1.0
        A = np.zeros((B, N))
        a0 = np.asarray(dyn.a0, float)
        a1 = np.asarray(dyn.a1, float)
        beta_b = np.broadcast_to(beta[None, :, None], (B, N, Q))

    mr_sum = np.zeros(B)
    attr_sum = np.zeros((B, N))
    pattern_w: list[dict] = [dict() for _ in range(B)]
    disc = 1.0

    for k in range(H):
        a = genomes[:, k, :].astype(int).copy()                      # (B, N)

        # --- feasibility projection (InfraEnv.feasible_actions; d-free) ---
        under_ren = h > 0.0
        bad_repair = (a == _REPAIR) & (under_ren | (r != 0) | (not allow_repair))
        bad_renovate = (a == _RENOVATE) & under_ren
        bad_restrict = (a == _RESTRICT) & (under_ren | (ell != 0) | (not allow_restrict))
        a[bad_repair | bad_renovate | bad_restrict] = _NONE
        ren = a == _RENOVATE
        rep = a == _REPAIR
        res = a == _RESTRICT

        # --- pre-decision cost: exact construction + EXPECTED risk ---
        maint = c_ren * ren + c_rep * rep
        risk = risk_unit * R
        mr_sum += disc * (maint + risk).sum(axis=1)
        attr_sum += disc * (maint + risk)

        # --- post-decision state ---
        h_post = np.where(ren, 1.0, h)
        r_post = np.where(rep, 1.0, r)
        ell_post = np.where(res, 1.0, ell)

        # --- repair: transform the segment belief, start a new segment ---
        if rep.any():
            bi, ni = np.nonzero(rep)
            if markov:
                bel = belief[bi, ni]                                  # (K, G)
                fm = bel * failed_g[ni]
                mass = fm.sum(axis=1)
                e_idx = (ell_post[bi, ni] > 0.0).astype(int)
                one = np.einsum('kg,kgh->kh', np.einsum('kg,kgh->kh', fm, Prep[ni]),
                                Mtr[e_idx, ni])
                p_refail = np.where(mass > 0.0,
                                    (one * failed_g[ni]).sum(axis=1) / np.maximum(mass, 1e-300),
                                    0.0)
                belief[bi, ni] = np.einsum('kg,kgh->kh', bel, Prep[ni])
            else:
                x_new, w_new = gamma_repair_atoms(x[bi, ni], w[bi, ni], A[bi, ni],
                                                  beta[ni], alpha, delta, int(repair_bins))
                # one-step re-failure probability given a failed pre-repair state
                a_step = np.where(ell_post[bi, ni] > 0.0, a1[ni], a0[ni])   # (K,)
                from_failed = x_new >= d_fail - delta - 1e-9                # (K, Q)
                ex = blended_exceed(d_fail - x_new, a_step[:, None], beta[ni][:, None], alpha)
                num = (w_new * from_failed * ex).sum(axis=1)
                den = (w_new * from_failed).sum(axis=1)
                p_refail = np.where(den > 0.0, num / np.maximum(den, 1e-300), 0.0)
                x[bi, ni] = x_new
                w[bi, ni] = w_new
                A[bi, ni] = 0.0
            carry[bi, ni] = R[bi, ni] * p_refail
            psum[bi, ni] = 0.0

        # --- closure pattern of s_post (deterministic) ---
        renov = h_post > 0.0
        restr = ell_post > 0.0
        kappa = np.where(renov, 2, np.where(restr, 1, 0)).astype(np.uint8)
        attr_sum += disc * (np.where(renov, ct_ren, 0.0)
                            + np.where(restr & ~renov, ct_res, 0.0))
        active = kappa.any(axis=1)
        if active.any():
            uniq, inv = np.unique(kappa[active], axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            gids = [table.id_for(row) for row in uniq]
            for b_idx, j in zip(np.nonzero(active)[0], inv):
                dct = pattern_w[int(b_idx)]
                g = gids[int(j)]
                dct[g] = dct.get(g, 0.0) + disc

        # --- transition: degradation belief (frozen under renovation) ---
        under = h_post > 0.0
        if markov:
            nb0 = np.einsum('bng,ngh->bnh', belief, Mtr[0])
            nb1 = np.einsum('bng,ngh->bnh', belief, Mtr[1])
            new = np.where((ell_post > 0.0)[..., None], nb1, nb0)
            belief = np.where(under[..., None], belief, new)
            pfail = np.where(under, 0.0, (belief * failed_g[None]).sum(axis=2))
        else:
            A = np.where(under, A, A + np.where(ell_post > 0.0, a1, a0))
            mask = (w > 0.0) & (~under)[..., None]
            pf = np.zeros_like(w)
            if mask.any():
                Ab = np.broadcast_to(A[..., None], w.shape)
                pf[mask] = w[mask] * blended_exceed(d_fail - x[mask], Ab[mask],
                                                    beta_b[mask], alpha)
            pfail = pf.sum(axis=2)

        # --- renovation progress (deterministic drift) and completion ---
        h_new = np.where(under, h_post - mu_dt, h_post)
        completed = under & (h_new <= 0.0)
        h_new = np.where(h_new <= 0.0, 0.0, h_new)
        ell_new = np.where(completed, 0.0, ell_post)
        r_new = np.where(completed, 0.0, r_post)

        psum = np.where(under, psum, psum + pfail)
        R = np.where(under, 0.0, psum + carry)
        if completed.any():
            bi, ni = np.nonzero(completed)
            if markov:
                belief[bi, ni, :] = 0.0
                belief[bi, ni, zero_bin[ni]] = 1.0
            else:
                x[bi, ni, :] = 0.0
                w[bi, ni, :] = 0.0
                w[bi, ni, 0] = 1.0
                A[bi, ni] = 0.0
            psum[bi, ni] = 0.0
            carry[bi, ni] = 0.0
            R[bi, ni] = 0.0

        h, ell, r = h_new, ell_new, r_new
        disc *= gamma

    return SimResult(mr_sum=mr_sum, pattern_w=pattern_w, attr_sum=attr_sum, n_scen=1)
