"""Analytical (expected-cost) plan evaluation under RANDOM renovation durations
(synthesis paper D29: Wiener progress for both families; the Markov twin's geometric
completion is covered too).

Why it stays exact. While an asset renovates (h > 0) every intent is projected to none
and its condition is frozen, so the completion time tau of a renovation does not depend
on the plan: its law f(m) = P(tau = m) comes from env/renovation.py::progress_pmf (from
h = 1; from the observed root h0 for a renovation in progress at the root). A completion
resets the asset completely (d = 0, ell = r = 0, nf = 0, no carry), so everything after a
completion at epoch s depends only on s and the plan. Per asset and intent column:

* renovation mass enters only at the column's renovate genes g_1 < ... < g_G. A free
  branch started at s renovates at the first gene >= s, so the entry mass of gene g_j is
  the root (if free and g_j is its first gene) plus the completion masses q[s] for
  s in (g_{j-1}, g_j]; q[g + m] += p_g f(m). One pass over the genes.
* the branch's expected construction + risk from s to its renovate epoch (inclusive) is a
  *segment*: the deterministic evaluator's risk recursion from a fresh start, fixed by the
  offsets of its first feasible repair and first feasible restrict (the r / ell latches
  only clear at completion) and its length. Segments are memoised per asset (relative to
  s, scaled by gamma^s); the root branch is a segment from the observed root state.
* class marginals per epoch: P(renovating at k) = sum_g p_g S(k - g) (+ S0(k) for a root
  in renovation), P(restricted at k) from the branches' restrict intervals.

Travel: assets are independent given the plan, so each epoch's joint closure pattern is
the product of the per-asset class marginals. Patterns are enumerated best first until
the covered mass reaches 1 - eps or the cap (decision D5: no mean field; cap and
renormalise), and enter ``pattern_w`` with weight gamma^k * P / covered — the weights stay
linear, so PatternCostCache, PLBE and ``settle`` are unchanged.

Validated against Monte Carlo with sampled durations (tests/test_duration_axis.py).
"""
from __future__ import annotations

import hashlib
import heapq

import numpy as np

from env.mdp import InfraEnv
from env.renovation import progress_pmf
from agents.clairvoyant import _asset_params, _markov_grid, _markov_pc, _nearest_bins
from agents.ga.scenarios import Dynamics
from agents.ga.simulate import SimResult

_NONE = InfraEnv.ACTION_NONE
_REPAIR = InfraEnv.ACTION_REPAIR
_RENOVATE = InfraEnv.ACTION_RENOVATE
_RESTRICT = InfraEnv.ACTION_RESTRICT

_NO = -1                     # "no such offset"


def effective_sigma(cfg) -> np.ndarray:
    """Per-asset progress volatility the env applies: (1 - det_blend) * sigma_h on the
    Wiener paths (env/degradation.py::wiener_step); 0 for the markov deterministic drift."""
    N = int(cfg.n_assets)
    sig = np.broadcast_to(np.asarray(cfg.sigma_h, dtype=float), (N,)).copy()
    if str(getattr(cfg, 'dynamics', 'gamma_wiener')) == 'markov':
        if np.all(sig == 0.0):
            return np.zeros(N)
        if str(getattr(cfg, 'markov_renovation', 'geometric')) != 'wiener':
            return sig                                    # geometric: random (flag only)
    return (1.0 - float(getattr(cfg, 'det_blend', 0.0))) * sig


def durations_random(cfg) -> bool:
    return bool(np.any(effective_sigma(cfg) > 0.0))


def completion_pmf(cfg, i: int, h0: float, horizon: int) -> np.ndarray:
    """f[m] = P(tau = m), m = 1..horizon, for asset i from remaining work h0."""
    dyn = Dynamics.from_config(cfg)
    if dyn.geometric_ren:
        q = float(dyn.q_geo[i])
        m = np.arange(horizon + 1)
        f = np.where(m >= 1, q * (1.0 - q) ** np.maximum(m - 1, 0), 0.0)
        return f
    return progress_pmf(float(dyn.mu_dt[i]), float(effective_sigma(cfg)[i] * np.sqrt(cfg.dt)),
                        float(h0), int(horizon))


def survival(f: np.ndarray) -> np.ndarray:
    """S[m] = P(tau > m), m = 0..len(f)-1 (S[0] = 1)."""
    return 1.0 - np.cumsum(f)


# ---------------------------------------------------------------------------
# Segment kernel: expected construction + risk of free branches (one asset)
# ---------------------------------------------------------------------------

class _AssetCtx:
    """Per-asset constants and the fresh-segment memo (survives rounds: a fresh segment
    does not depend on the root)."""

    def __init__(self, cfg, i: int, repair_bins: int):
        from agents.ga.analytical import gamma_repair_atoms, blended_exceed
        self._repair_atoms, self._exceed = gamma_repair_atoms, blended_exceed
        dyn = Dynamics.from_config(cfg)
        self.i = i
        self.p = _asset_params(cfg, i)
        self.markov = dyn.kind == 'markov'
        self.alpha = 1.0 - float(getattr(cfg, 'det_blend', 0.0))
        rate = cfg.risk_rate() if hasattr(cfg, 'risk_rate') else cfg.risk_base
        self.risk_unit = float(np.broadcast_to(rate, (cfg.n_assets,))[i]
                               * np.asarray(cfg.asset_lengths_m, float)[i] * cfg.dt)
        self.c_ren = float(np.asarray(cfg.c_ren, float)[i])
        self.c_rep = float(np.asarray(cfg.c_rep, float)[i])
        self.d_fail = float(cfg.d_fail)
        self.delta = float(cfg.delta_repair)
        self.gamma = float(cfg.gamma)
        self.beta = float(dyn.beta[i])
        self.a0 = float(dyn.a0[i])
        self.a1 = float(dyn.a1[i])
        self.M = int(repair_bins)
        self.memo: dict = {}
        self._mk: dict = {}

    def _markov_tables(self, d0: float):
        key = round(float(d0), 12)
        if key not in self._mk:
            p = self.p
            grid = _markov_grid(p, float(d0))
            n = len(grid)
            step = 1.0 / p['K']
            tgt = np.minimum(1.0, grid + step)
            tgt = np.where(tgt >= 1.0 - 1e-9, 1.0, tgt)
            ti = _nearest_bins(grid, tgt)
            Mt = np.zeros((2, n, n))
            for e in (0, 1):
                pc = np.asarray(_markov_pc(p, grid, float(e)), dtype=float)
                Mt[e, np.arange(n), ti] += pc
                Mt[e, np.arange(n), np.arange(n)] += 1.0 - pc
            Prep = np.zeros((n, n))
            Prep[np.arange(n), _nearest_bins(grid, np.maximum(0.0, grid - self.delta))] = 1.0
            failed = grid >= self.d_fail
            b0 = int(_nearest_bins(grid, [float(d0)])[0])
            self._mk[key] = (Mt, Prep, failed, b0)
        return self._mk[key]

    def segments(self, d0, ell0, r0, carry0, L, o_rep, o_res, has_ren) -> np.ndarray:
        """Discounted (relative to the segment start) construction + expected risk of K
        segments from one start state. Segment k runs offsets 0..L[k] with the renovation
        at offset L[k] if has_ren[k], else offsets 0..L[k]-1 (open to the horizon)."""
        L = np.asarray(L, int)
        o_rep = np.asarray(o_rep, int)
        o_res = np.asarray(o_res, int)
        has_ren = np.asarray(has_ren, bool)
        K = len(L)
        last = np.where(has_ren, L, L - 1)                  # last costed offset
        n_max = int(last.max()) if K else -1
        cost = np.zeros(K)
        R = np.full(K, float(carry0))
        carry = R.copy()
        psum = np.zeros(K)
        ell = np.full(K, float(ell0))
        if self.markov:
            Mt, Prep, failed, b0 = self._markov_tables(d0)
            bel = np.zeros((K, len(failed)))
            bel[:, b0] = 1.0
        else:
            Q = self.M + 2
            x = np.zeros((K, Q))
            w = np.zeros((K, Q))
            x[:, 0] = float(d0)
            w[:, 0] = 1.0
            A = np.zeros(K)
        disc = 1.0
        for n in range(n_max + 1):
            alive = n <= last
            ren = alive & has_ren & (n == L)
            rep = alive & (n == o_rep)
            res = alive & (n == o_res)
            cost += np.where(alive, disc * (self.c_ren * ren + self.c_rep * rep
                                            + self.risk_unit * R), 0.0)
            ell_post = np.where(res, 1.0, ell)
            if rep.any():
                k = np.nonzero(rep)[0]
                if self.markov:
                    b = bel[k]
                    fm = b * failed
                    mass = fm.sum(axis=1)
                    e_idx = (ell_post[k] > 0.0).astype(int)
                    one = np.stack([(fm[j] @ Prep) @ Mt[e_idx[j]] for j in range(len(k))])
                    p_refail = np.where(mass > 0.0, (one * failed).sum(axis=1)
                                        / np.maximum(mass, 1e-300), 0.0)
                    bel[k] = b @ Prep
                else:
                    beta_k = np.full(len(k), self.beta)
                    x_new, w_new = self._repair_atoms(x[k], w[k], A[k], beta_k, self.alpha,
                                                      self.delta, self.M)
                    a_step = np.where(ell_post[k] > 0.0, self.a1, self.a0)
                    from_failed = x_new >= self.d_fail - self.delta - 1e-9
                    ex = self._exceed(self.d_fail - x_new, a_step[:, None], beta_k[:, None],
                                      self.alpha)
                    num = (w_new * from_failed * ex).sum(axis=1)
                    den = (w_new * from_failed).sum(axis=1)
                    p_refail = np.where(den > 0.0, num / np.maximum(den, 1e-300), 0.0)
                    x[k], w[k] = x_new, w_new
                    A[k] = 0.0
                carry[k] = R[k] * p_refail
                psum[k] = 0.0
            go = alive & ~ren                                   # transition to n + 1
            if self.markov:
                nb = np.where((ell_post > 0.0)[:, None], bel @ Mt[1], bel @ Mt[0])
                bel = np.where(go[:, None], nb, bel)
                pfail = (bel * failed).sum(axis=1)
            else:
                A = np.where(go, A + np.where(ell_post > 0.0, self.a1, self.a0), A)
                pf = np.zeros_like(w)
                mask = (w > 0.0) & go[:, None]
                if mask.any():
                    Ab = np.broadcast_to(A[:, None], w.shape)
                    pf[mask] = w[mask] * self._exceed(self.d_fail - x[mask], Ab[mask],
                                                      np.full(int(mask.sum()), self.beta),
                                                      self.alpha)
                pfail = pf.sum(axis=1)
            psum = np.where(go, psum + pfail, psum)
            R = np.where(go, psum + carry, R)
            ell = ell_post
            disc *= self.gamma
        return cost

    def fresh(self, keys: list) -> np.ndarray:
        """Memoised fresh-start segments; ``keys`` = [(L, o_rep, o_res, has_ren)]."""
        miss = [k for k in dict.fromkeys(keys) if k not in self.memo]
        if miss:
            arr = np.array(miss, dtype=int)
            vals = self.segments(0.0, 0.0, 0.0, 0.0, arr[:, 0], arr[:, 1], arr[:, 2],
                                 arr[:, 3].astype(bool))
            for k, v in zip(miss, vals):
                self.memo[k] = float(v)
        return np.array([self.memo[k] for k in keys])


# ---------------------------------------------------------------------------
# Per-column expectation
# ---------------------------------------------------------------------------

def _first_at_or_after(sorted_epochs: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Index into ``sorted_epochs`` of the first entry >= s (len if none)."""
    return np.searchsorted(sorted_epochs, s, side='left')


class _RoundCtx:
    """Everything that depends on (cfg, root, H): completion tables, the per-asset contexts
    (shared across rounds through ``_CFG_STATE``) and the column cache."""

    def __init__(self, cfg, root, H: int, assets: list[_AssetCtx]):
        N = int(cfg.n_assets)
        self.H = H
        self.assets = assets
        self.f = [completion_pmf(cfg, i, 1.0, H) for i in range(N)]
        self.S = [survival(f) for f in self.f]
        self.root = {
            'd': np.asarray(root.d, float), 'h': np.asarray(root.h, float),
            'ell': np.asarray(root.ell, float), 'r': np.asarray(root.r, float),
            'nf': np.asarray(root.n_fail, float)}
        self.f0 = [completion_pmf(cfg, i, float(self.root['h'][i]), H)
                   if self.root['h'][i] > 0.0 else None for i in range(N)]
        self.S0 = [survival(f) if f is not None else None for f in self.f0]
        self.cols: dict = {}
        self.allow_repair = bool(cfg.allow_repair)
        self.allow_restrict = bool(cfg.allow_restrict)
        self.gamma = float(cfg.gamma)
        self.gpow = self.gamma ** np.arange(H + 1)

    def column(self, i: int, col: np.ndarray):
        """(expected construction + risk, class marginals (H, 3)) of asset i's column."""
        key = (i, col.tobytes())
        hit = self.cols.get(key)
        if hit is not None:
            return hit
        H = self.H
        ac = self.assets[i]
        f, S = self.f[i], self.S[i]
        genes = np.flatnonzero(col == _RENOVATE)
        reps = np.flatnonzero(col == _REPAIR) if self.allow_repair else np.zeros(0, int)
        ress = np.flatnonzero(col == _RESTRICT) if self.allow_restrict else np.zeros(0, int)
        h0 = self.root['h'][i]
        root_free = h0 <= 0.0
        q = np.zeros(H + 1)
        P2 = np.zeros(H)
        P1d = np.zeros(H + 1)                 # difference array for P(restricted)
        if not root_free:
            q[1:] += self.f0[i][1:H + 1]
            P2 += self.S0[i][:H]
        prev = -1
        first_gene = int(genes[0]) if genes.size else None
        for g in genes:
            g = int(g)
            p_g = q[prev + 1:g + 1].sum()
            if root_free and g == first_gene:
                p_g += 1.0
            if p_g > 0.0:
                m_hi = H - g                                         # q[g+m], m <= H-g
                q[g + 1:H + 1] += p_g * f[1:m_hi + 1]
                P2[g:] += p_g * S[:H - g]
            prev = g
        # branches: root (if free) + fresh starts s in 1..H-1 with q[s] > 0
        mr = 0.0
        starts = np.flatnonzero(q[1:H] > 0.0) + 1
        if starts.size:
            gi = _first_at_or_after(genes, starts)
            has_ren = gi < genes.size
            t_end = np.where(has_ren, genes[np.minimum(gi, max(genes.size - 1, 0))]
                             if genes.size else H, H)
            L = t_end - starts
            o_rep = self._first_in(reps, starts, t_end)
            o_res = self._first_in(ress, starts, t_end)
            keys = list(zip(L.tolist(), o_rep.tolist(), o_res.tolist(),
                            has_ren.astype(int).tolist()))
            seg = ac.fresh(keys)
            mr += float((q[starts] * self.gpow[starts] * seg).sum())
            has_res = o_res != _NO
            np.add.at(P1d, starts[has_res] + o_res[has_res], q[starts[has_res]])
            np.add.at(P1d, t_end[has_res], -q[starts[has_res]])
        if root_free:
            rt = self.root
            t_root = first_gene if first_gene is not None else H
            has_ren0 = first_gene is not None
            o_rep0 = (self._first_in(reps, np.array([0]), np.array([t_root]))[0]
                      if rt['r'][i] == 0.0 else _NO)
            o_res0 = (self._first_in(ress, np.array([0]), np.array([t_root]))[0]
                      if rt['ell'][i] == 0.0 else _NO)
            failed0 = rt['d'][i] >= ac.d_fail
            carry0 = rt['nf'][i] if failed0 else 0.0
            mr += float(ac.segments(rt['d'][i], rt['ell'][i], rt['r'][i], carry0,
                                    [t_root], [o_rep0], [o_res0], [has_ren0])[0])
            r_start = 0 if rt['ell'][i] > 0.0 else (o_res0 if o_res0 != _NO else None)
            if r_start is not None and r_start < t_root:
                P1d[r_start] += 1.0
                P1d[t_root] -= 1.0
        P1 = np.cumsum(P1d)[:H]
        P1 = np.clip(P1, 0.0, 1.0)
        P2 = np.clip(P2, 0.0, 1.0)
        marg = np.stack([np.clip(1.0 - P1 - P2, 0.0, 1.0), P1, P2], axis=1)
        out = (mr, marg)
        if len(self.cols) > 20000:
            self.cols.clear()
        self.cols[key] = out
        return out

    @staticmethod
    def _first_in(epochs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Offset (from lo) of the first entry of sorted ``epochs`` in [lo, hi), else -1."""
        if epochs.size == 0:
            return np.full(len(lo), _NO)
        j = np.searchsorted(epochs, lo, side='left')
        ok = j < epochs.size
        e = epochs[np.minimum(j, epochs.size - 1)]
        ok &= e < hi
        return np.where(ok, e - lo, _NO)


# ---------------------------------------------------------------------------
# Pattern enumeration
# ---------------------------------------------------------------------------

def enumerate_patterns(marg: np.ndarray, cap: int, eps: float):
    """Most probable joint closure patterns of independent assets with class marginals
    ``marg`` (N, 3), best first, until covered mass >= 1 - eps or ``cap`` patterns.
    Returns [(row uint8 (N,), probability / covered)]."""
    N = marg.shape[0]
    order = np.argsort(-marg, axis=1, kind='stable')
    pr = np.take_along_axis(marg, order, axis=1)
    base = order[:, 0].astype(np.uint8)
    unc = np.flatnonzero(pr[:, 0] < 1.0 - 1e-12)
    if unc.size == 0:
        return [(base, 1.0)]
    nz = (pr[unc] > 1e-15).sum(axis=1)
    p0 = float(np.prod(pr[unc, 0]))
    start = (0,) * unc.size
    heap = [(-p0, start)]
    seen = {start}
    out, covered = [], 0.0
    while heap and len(out) < cap and covered < 1.0 - eps:
        negp, idx = heapq.heappop(heap)
        p = -negp
        row = base.copy()
        for j, a in enumerate(unc):
            row[a] = order[a, idx[j]]
        out.append((row, p))
        covered += p
        for j, a in enumerate(unc):
            nj = idx[j] + 1
            if nj < nz[j]:
                nidx = idx[:j] + (nj,) + idx[j + 1:]
                if nidx not in seen:
                    seen.add(nidx)
                    heapq.heappush(heap, (-(p * pr[a, nj] / pr[a, idx[j]]), nidx))
    return [(row, p / covered) for row, p in out]


# ---------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------

_CFG_STATE: dict = {'cfg': None, 'assets': None, 'round': None, 'round_key': None,
                    'patterns': {}}


def forget_table(table) -> int:
    """Drop the pattern-memo entries holding ids of ``table`` (after ``table.compact``).
    Returns the number of entries dropped."""
    pc = _CFG_STATE['patterns']
    tkey = id(table)
    stale = [k for k in pc if k[0] == tkey]
    for k in stale:
        del pc[k]
    return len(stale)


def _state_for(cfg, root, H: int, repair_bins: int) -> _RoundCtx:
    st = _CFG_STATE
    if st['cfg'] is not cfg or st['assets'] is None or st['assets'][0].M != int(repair_bins):
        st.update(cfg=cfg, round=None, round_key=None, patterns={},
                  assets=[_AssetCtx(cfg, i, repair_bins) for i in range(int(cfg.n_assets))])
    rk = (H, np.asarray(root.d, float).tobytes(), np.asarray(root.h, float).tobytes(),
          np.asarray(root.ell, float).tobytes(), np.asarray(root.r, float).tobytes(),
          np.asarray(root.n_fail, float).tobytes())
    if st['round_key'] != rk:
        st['round'] = _RoundCtx(cfg, root, H, st['assets'])
        st['round_key'] = rk
    return st['round']


def class_marginals(cfg, root, X: np.ndarray, repair_bins: int | None = None) -> np.ndarray:
    """(H, N, 3) per-epoch closure-class marginals of intent plan ``X`` (H, N) — the
    random-duration analogue of ``closure_trajectory`` for the per-asset proposals."""
    X = np.asarray(X)
    H, N = X.shape
    if repair_bins is None:
        cur = _CFG_STATE['assets']
        repair_bins = cur[0].M if (cur and _CFG_STATE['cfg'] is cfg) else 16
    rc = _state_for(cfg, root, H, repair_bins)
    return np.stack([rc.column(i, np.ascontiguousarray(X[:, i]))[1] for i in range(N)], axis=1)


def simulate_analytical_random(genomes: np.ndarray, root, cfg, table,
                               f1_lut: tuple[np.ndarray, np.ndarray], repair_bins: int = 48,
                               pattern_cap: int = 16, pattern_eps: float = 0.01) -> SimResult:
    """Same contract as ``simulate_analytical`` (n_scen = 1), for random durations."""
    genomes = np.asarray(genomes)
    B, H, N = genomes.shape
    rc = _state_for(cfg, root, H, repair_bins)
    ct_ren, ct_res = (np.asarray(v, float) for v in f1_lut)
    disc = rc.gpow[:H]
    mr_sum = np.zeros(B)
    attr_sum = np.zeros((B, N))
    margs = np.zeros((B, H, N, 3))
    for b in range(B):
        for i in range(N):
            mr, marg = rc.column(i, np.ascontiguousarray(genomes[b, :, i]))
            mr_sum[b] += mr
            attr_sum[b, i] = mr + float((disc * (marg[:, 2] * ct_ren[i]
                                                 + marg[:, 1] * ct_res[i])).sum())
            margs[b, :, i, :] = marg
    # Memo of the enumerated patterns per marginal row, compact form (2026-11-13): key =
    # 16-byte digest of the (N, 3) marginals instead of their 480 raw bytes; value = two
    # small arrays instead of a list of (gid, p) tuples (~2.1 kB -> ~0.5 kB per entry; the
    # memo sat at its old 200k cap in long duration-noise runs; cap now 50k, ~35 MB). Same
    # gids, probabilities and summation order -> identical pattern weights (a cleared entry
    # is re-enumerated to the same patterns and ids).
    pcache = _CFG_STATE['patterns']
    tkey = id(table)
    pattern_w: list[dict] = [dict() for _ in range(B)]
    for b in range(B):
        dct = pattern_w[b]
        for k in range(H):
            mk = (tkey, hashlib.blake2b(margs[b, k].tobytes(), digest_size=16).digest())
            pats = pcache.get(mk)
            if pats is None:
                lst = [(table.id_for(row), p) for row, p in
                       enumerate_patterns(margs[b, k], pattern_cap, pattern_eps) if row.any()]
                pats = (np.array([g for g, _ in lst], dtype=np.int64),
                        np.array([p for _, p in lst], dtype=np.float64))
                if len(pcache) > 50000:
                    pcache.clear()
                pcache[mk] = pats
            for gid, p in zip(pats[0].tolist(), pats[1].tolist()):
                dct[gid] = dct.get(gid, 0.0) + disc[k] * p
    return SimResult(mr_sum=mr_sum, pattern_w=pattern_w, attr_sum=attr_sum, n_scen=1)
