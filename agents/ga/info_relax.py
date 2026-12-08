"""Information-relaxation dual bound for the synthesis paper (Option A, D26 item 6).

Brown, Smith & Sun (2010): for any penalty Z with E_π[Z] = 0 under every
non-anticipative policy π,

    C* = min_π E[c − Z]  ≥  E_ω[ min_a ( c(a, ω) − Z(a, ω) ) ]  =: LB_IR,

and Z = 0 is the perfect-information value C^PI. The penalty used here is the
value-function martingale

    Z = Σ_t γ^{t+1} ( V̂_{t+1}(s_{t+1}) − E[ V̂_{t+1}(s_{t+1}) | s_t, a_t ] ),

which makes the bound tight on every path when V̂ = V*. Any λ·Z is feasible too.

Why it is separable. Renovation durations are deterministic (D15, every
sigma_h = 0), so the only randomness is per-asset degradation, and each asset's
transition depends on its own state and action only. With V̂ = Σ_i V̂_i the
penalty is a sum of per-asset terms, which ``agents.clairvoyant.perasset_dp``
absorbs as an additive cost (its ``penalty`` hook); renovation transitions are
deterministic, so they carry no term.

V̂_i (``expected_perasset_dp``) is the expected-cost per-asset DP over all four
actions — the expectation analogue of the pathwise ``perasset_dp`` — on a
condition partition whose left edges include d_fail (so the failed status, and
hence the nf transition, is constant on every cell), 1 (the clamp atom) and, for
Markov, every k/K. V̂_i is a step function of d on that partition. Its quality only
affects how tight the bound is; validity needs only that the conditional mean of
the penalty is exactly zero, which holds because ``Penalty.next_probs`` gives the
EXACT probability of each next cell under the true continuous dynamics (Gamma CDF
differences; the Markov advance probability) — no quadrature bias.

Kinds of V̂: ``'netfree'`` (construction + risk) and ``'travel'`` (plus the asset's
own single-asset travel with every other asset at nominal, ``_single_asset_travel``;
path-independent, as a penalty must be).

The inner problem is solved by the PI solver (per-asset DP + BCD), a heuristic:
the reported LB_IR is an estimate with the same status as the PI estimate, not a
certified bound.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammainc

from agents.clairvoyant import (_asset_params, _markov_pc, _renovation_completion,
                                _single_asset_travel)


def cell_edges(p: dict, n_grid: int = 128) -> np.ndarray:
    """Sorted left edges of the condition partition: a uniform grid of ``n_grid``
    cells on [0, 1), plus d_fail, 1 (the clamp atom gets its own cell) and, for
    Markov, every state k/K. The special values are kept exactly; grid points within
    1e-9 of one are dropped."""
    special = [0.0, float(p['d_fail']), 1.0]
    if p.get('dynamics', 'gamma_wiener') == 'markov':
        K = int(p['K'])
        special += [k / K for k in range(K + 1)]
    special = np.unique(np.asarray(special, dtype=float))
    grid = np.linspace(0.0, 1.0, n_grid + 1)
    keep = [x for x in grid if np.min(np.abs(special - x)) > 1e-9]
    return np.sort(np.concatenate([special, keep]))


class Penalty:
    """Per-asset penalty callable for ``perasset_dp`` / ``asset_plan_cost``.

    ``W`` (H+1, B, 2, 2, NF1) is V̂_i relative-discounted (cost-to-go measured at
    epoch t), ``W[H] = 0``. ``__call__`` returns λ γ^{t+1} (m − v): the cost the inner
    problem ADDS (= −z_t), with m = E[V̂_{t+1}] from the post-decision state and v the
    value at the realized next state."""

    def __init__(self, p: dict, edges: np.ndarray, W: np.ndarray, gamma: float,
                 lam: float = 1.0, Wr: np.ndarray | None = None, ker=None):
        self.p = p
        # random durations (D29): V-hat of renovating states on the progress cells of
        # ``ker`` (env/renovation.py::ProgressKernel), Wr (H+1, n_h); None = deterministic
        self.Wr = Wr
        self.ker = ker
        self.edges = np.asarray(edges, dtype=float)
        self.W = W
        self.H = W.shape[0] - 1
        self.nfh = W.shape[-1] - 1
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.failed = self.edges >= p['d_fail']
        self._pcache: dict = {}

    # -- exact next-cell distribution ------------------------------------------------
    def bin_of(self, d) -> np.ndarray:
        b = np.searchsorted(self.edges, np.asarray(d, dtype=float), side='right') - 1
        return np.clip(b, 0, len(self.edges) - 1)

    def next_probs(self, d_post, ell_post) -> np.ndarray:
        """(n, B): P(next condition in cell b | post-decision condition, ℓ), exact."""
        p = self.p
        d = np.atleast_1d(np.asarray(d_post, dtype=float))
        B = len(self.edges)
        P = np.zeros((d.size, B))
        rows = np.arange(d.size)
        if p.get('dynamics', 'gamma_wiener') == 'markov':
            pc = np.asarray(_markov_pc(p, d, float(ell_post)), dtype=float)
            dn = np.minimum(1.0, d + 1.0 / p['K'])
            dn = np.where(dn >= 1.0 - 1e-9, 1.0, dn)
            np.add.at(P, (rows, self.bin_of(d)), 1.0 - pc)
            np.add.at(P, (rows, self.bin_of(dn)), pc)
            return P
        ai = (1.0 - (1.0 - p['f']) * float(ell_post)) * p['alpha0'] * p['dt']
        if ai <= 0.0:
            P[rows, self.bin_of(d)] = 1.0
            return P
        x = self.edges[None, :] - d[:, None]                       # (n, B)
        F = gammainc(max(ai, 1e-12), p['beta'] * np.maximum(x, 0.0))
        P[:, :-1] = F[:, 1:] - F[:, :-1]
        P[:, -1] = 1.0 - F[:, -1]                                  # clamp atom at d = 1
        return P

    def _probs_cached(self, d_post, ell_post) -> np.ndarray:
        d = np.atleast_1d(np.asarray(d_post, dtype=float))
        if d.size < 8:
            return self.next_probs(d, ell_post)
        key = (int(ell_post), d.size, hash(d.tobytes()))
        P = self._pcache.get(key)
        if P is None:
            if len(self._pcache) > 64:
                self._pcache.clear()
            P = self._pcache[key] = self.next_probs(d, ell_post)
        return P

    # -- the hook --------------------------------------------------------------------
    def __call__(self, t, d_post, ell_post, r_post, d_next, nf_cur) -> np.ndarray:
        d_post = np.atleast_1d(np.asarray(d_post, dtype=float))
        nfc = np.clip(np.asarray(nf_cur).astype(int), 0, self.nfh)
        if t + 1 >= self.H or self.lam == 0.0:
            return np.zeros((d_post.size, nfc.size))
        Wn = self.W[t + 1][:, int(ell_post), int(r_post), :]       # (B, NF1)
        M = np.where(self.failed[:, None], Wn[:, np.minimum(nfc + 1, self.nfh)],
                     Wn[:, 0][:, None])                            # (B, NF): next value per cell
        m = self._probs_cached(d_post, ell_post) @ M               # (n, NF)
        v = M[self.bin_of(d_next), :]                              # (n, NF)
        return self.lam * self.gamma ** (t + 1) * (m - v)

    def ren(self, t, h_post, h_new) -> float:
        """The added cost (= -z_t) of a renovating transition t -> t+1 from post-decision
        remaining work ``h_post`` to the realised ``h_new`` (<= 0: completed, the asset is
        fresh at t+1). Exact zero mean: ``ker.push`` is the exact one-step law from
        ``h_post``. Deterministic durations: 0."""
        if self.ker is None or t + 1 >= self.H or self.lam == 0.0:
            return 0.0
        Wr_n = self.Wr[t + 1]
        w_fresh = float(self.W[t + 1][0, 0, 0, 0])
        M, c = self.ker.push([float(h_post)])
        m = float(M[0] @ Wr_n) + float(c[0]) * w_fresh
        v = w_fresh if h_new <= 0.0 else float(Wr_n[int(self.ker.cell_of(h_new))])
        return self.lam * self.gamma ** (t + 1) * (m - v)

    def ren_series(self, h_post, h_new) -> np.ndarray:
        """``ren(t, h_post, h_new)`` for every t = 0..H-1 at once, shape (H,): the
        project-noise DP (D30) prices one progress step at every start epoch."""
        out = np.zeros(self.H)
        if self.ker is None or self.lam == 0.0 or self.H < 2:
            return out
        Wr_n = self.Wr[1:self.H]                                   # t + 1 = 1..H-1
        w_fresh = self.W[1:self.H, 0, 0, 0, 0]
        M, c = self.ker.push([float(h_post)])
        m = Wr_n @ M[0] + float(c[0]) * w_fresh
        v = w_fresh if h_new <= 0.0 else Wr_n[:, int(self.ker.cell_of(h_new))]
        out[:-1] = self.lam * self.gamma ** np.arange(1, self.H) * (m - v)
        return out


def expected_perasset_dp(p: dict, horizon: int, gamma: float,
                         travel_penalty: np.ndarray | None = None,
                         n_grid: int = 128, nf_max: int = 24,
                         return_renovation: bool = False, rep: str = 'mid'):
    """Expected-cost per-asset DP (all four actions) on the ``cell_edges`` partition.

    Same cost conventions as ``perasset_dp`` (risk charged pre-decision on failed
    cells, ``travel_penalty`` (3, H) undiscounted per-epoch cost by capacity class,
    renovation as a deterministic macro t → c(t)), but the next condition is
    averaged with the exact cell probabilities from the cell's left edge instead of
    following a replayed path. Returns ``(edges, W)`` with ``W`` (H+1, B, 2, 2, NF1)
    relative-discounted.

    Random durations (D29, Wiener progress, sigma_h > 0): renovating states get their own
    value table Wr (H+1, n_h) on the progress cells of an ``env.renovation.ProgressKernel``
    (cost while renovating: class-2 travel; completion -> the fresh state), and the
    renovate action's value is c_ren + class-2 travel + gamma * E[next | h = 1].
    ``return_renovation=True`` returns ``(edges, W, Wr, kernel)`` (Wr, kernel None under
    deterministic durations). The Markov twin's geometric completion is not supported.

    ``rep`` (2026-11-02, trafficless bound): the cell representative. 'mid' (default, the penalty's
    V̂); 'left' evaluates every cell at its left edge, the best condition in the cell. Degradation
    is stochastically increasing in d and every stage cost is non-decreasing in d, so the left-edge
    DP is <= the exact per-asset value at any condition in the cell (by backward induction) — a
    lower bound up to the progress-kernel discretisation of random durations."""
    if rep not in ('mid', 'left'):
        raise ValueError(f"rep must be 'mid' or 'left', got {rep!r}")
    if p.get('geometric_ren', False):
        raise ValueError('info_relax: geometric renovation completion is not supported; '
                         "use markov_renovation='wiener' (D29)")
    sig = float(p['sigma_h']) if p.get('wiener_ren', p.get('dynamics') != 'markov') else 0.0
    ker = None
    if sig > 0.0:
        from env.renovation import ProgressKernel
        ker = ProgressKernel(p['mu_h'] * p['dt'], sig * np.sqrt(p['dt']), 1.0)
        Th, ch = ker.push(ker.cen)                                   # renovating -> next
        M1, c1 = ker.push([1.0])                                     # renovate action
    H = int(horizon)
    g = float(gamma)
    tp = np.zeros((3, H)) if travel_penalty is None else np.asarray(travel_penalty, float)
    edges = cell_edges(p, n_grid)
    B = len(edges)
    NF1 = nf_max + 1
    pen = Penalty(p, edges, np.zeros((1, B, 2, 2, NF1)), g)        # transition tables only
    # Cell representatives = midpoints (the {1} atom: 1). Left edges bias the DP
    # toward slow degradation — half a cell lost per epoch, ~20 % optimistic on a
    # 128-cell Gamma grid (test_gamma_penalty_reduces_pathwise_spread).
    reps = (np.append(0.5 * (edges[:-1] + edges[1:]), edges[-1]) if rep == 'mid'
            else np.asarray(edges, dtype=float).copy())
    T = [pen.next_probs(reps, ell) for ell in (0.0, 1.0)]          # (B, B)
    rep_d = np.maximum(0.0, reps - p['delta'])
    R = [pen.next_probs(rep_d, ell) for ell in (0.0, 1.0)]         # repair then degrade
    failed = pen.failed
    nf_vec = np.arange(NF1)
    capped = np.minimum(nf_vec + 1, nf_max)
    risk_pre = np.where(failed, p['risk_base'] * p['L'] * p['dt'], 0.0)[:, None] * nf_vec[None, :]
    c_arr = _renovation_completion(p, np.zeros(H), H)
    gpow = g ** np.arange(H + 1)

    def cont(Wn_slice):
        """(B_next, NF_cur) value of the next cell given the current nf."""
        return np.where(failed[:, None], Wn_slice[:, capped], Wn_slice[:, 0][:, None])

    W = np.zeros((H + 1, B, 2, 2, NF1))
    Wr = np.zeros((H + 1, len(ker.cen))) if ker is not None else None
    for t in range(H - 1, -1, -1):
        Wn = W[t + 1]
        if ker is not None:
            w_fresh = Wn[0, 0, 0, 0]
            Wr[t] = tp[2, t] + g * (Th @ Wr[t + 1] + ch * w_fresh)
            ren = p['c_ren'] + tp[2, t] + g * (float(M1[0] @ Wr[t + 1]) + float(c1[0]) * w_fresh)
        else:
            c = int(c_arr[t])
            lock = sum(gpow[s - t] * tp[2, s] for s in range(t + 1, min(c, H)))
            ren = p['c_ren'] + tp[2, t] + lock + (gpow[c - t] * W[c, 0, 0, 0, 0] if c < H else 0.0)
        for ell in (0, 1):
            cls0 = 1 if ell else 0
            for r in (0, 1):
                best = risk_pre + tp[cls0, t] + g * (T[ell] @ cont(Wn[:, ell, r, :]))
                best = np.minimum(best, ren + risk_pre)
                if r == 0 and p['allow_repair']:
                    best = np.minimum(best, p['c_rep'] + risk_pre + tp[cls0, t]
                                      + g * (R[ell] @ cont(Wn[:, ell, 1, :])))
                if ell == 0 and p['allow_restrict']:
                    best = np.minimum(best, risk_pre + tp[1, t]
                                      + g * (T[1] @ cont(Wn[:, 1, r, :])))
                W[t, :, ell, r, :] = best
    if return_renovation:
        return edges, W, Wr, ker
    return edges, W


def build_penalties(env, horizon: int, kind: str = 'netfree', lam: float = 1.0,
                    n_grid: int = 128, nf_max: int = 24) -> list[Penalty]:
    """One ``Penalty`` per asset for ``solve_clairvoyant(..., penalties=...)``.
    ``kind``: 'netfree' (V̂ without travel) or 'travel' (V̂ with the asset's own
    single-asset travel, others nominal). Episode-independent."""
    cfg = env.config
    n = cfg.n_assets
    H = int(horizon)
    taus = None
    if kind == 'travel':
        edges = env.network.asset_edges
        if edges is None:
            edges = env.network.asset_indices[:, None]
        nominal = env.network.nominal_capacities
        factors = np.array([1.0, cfg.eta_load, cfg.eta_ren])
        taus = [_single_asset_travel(env, i, edges, nominal, factors) for i in range(n)]
    elif kind != 'netfree':
        raise ValueError(f"unknown ir_penalty kind {kind!r} (expected 'netfree' | 'travel')")
    out = []
    for i in range(n):
        p = _asset_params(cfg, i)
        tp = None if taus is None else np.repeat(taus[i][:, None], H, axis=1)
        cells, W, Wr, ker = expected_perasset_dp(p, H, cfg.gamma, travel_penalty=tp,
                                                 n_grid=n_grid, nf_max=nf_max,
                                                 return_renovation=True)
        out.append(Penalty(p, cells, W, cfg.gamma, lam, Wr=Wr, ker=ker))
    return out
