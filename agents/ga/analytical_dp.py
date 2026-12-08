"""Per-asset renovation DP under the BELIEF — proposal generator for the coordinate
descent (coord.py), 2026-10-18.

Why: the certainty-equivalent per-asset DP (clairvoyant.perasset_dp on one noise path)
proposes columns that are optimal for that path, not for the expected cost the planner
optimises; on converged syn1 plans it found 0.0–0.4 % where a GA round found 6.8 %. The
belief evaluator's per-asset risk is a function of the renovation schedule alone (no
repairs/restrictions in the column): after a renovation completes the asset is fresh,
and the expected failure counter at epoch k of a cycle that started at s is
R_k = sum_{m=1}^{k-s} P(fail after m increments) — exactly belief.py's psum recursion.
So a renovate-only column can be priced exactly under the belief, and the best such
column (given the other assets' closure classes through the (3, H) travel penalty) is a
DP over cycle start epochs: O(H^2) per asset.

Column semantics match simulate_analytical: risk is charged pre-decision at every epoch the
asset is free (including the renovation epoch itself), construction c_ren at the
renovation epoch, travel class 2 for the ceil(1 / mu_dt) epochs the asset is under
renovation and class 0 otherwise (class 1 is never proposed: the column has no
restrictions); R = 0 while under renovation; on completion the asset is fresh (d = 0,
latches cleared). The root cycle uses the observed d0, the restriction rate if the root
is restricted, and the inherited failure counter (carry); a root under renovation is
locked until it completes. Repairs/restrictions in the incumbent column are dropped by
the proposal (acceptance on the full belief decides whether that is an improvement).
"""
from __future__ import annotations

import numpy as np

from env.mdp import InfraEnv
from agents.clairvoyant import _asset_params, _markov_grid, _markov_pc, _nearest_bins
from agents.ga.analytical import blended_exceed
from agents.ga.analytical_random import completion_pmf, durations_random, survival
from agents.ga.scenarios import Dynamics
from env.renovation import deterministic_duration

_NONE, _RENOVATE = InfraEnv.ACTION_NONE, InfraEnv.ACTION_RENOVATE


class AnalyticalProposer:
    """Precomputes, per asset, the fresh-cycle and root-cycle failure probabilities
    over the remaining horizon; ``column(i, lut)`` returns the belief-optimal
    renovate-only column (H,) uint8 for asset ``i`` given the travel penalty ``lut``."""

    def __init__(self, cfg, root, horizon: int):
        self.cfg = cfg
        self.H = H = int(horizon)
        N = int(cfg.n_assets)
        dyn = Dynamics.from_config(cfg)
        self.markov = dyn.kind == 'markov'
        alpha = 1.0 - float(getattr(cfg, 'det_blend', 0.0))
        d_fail = float(cfg.d_fail)
        rate = cfg.risk_rate() if hasattr(cfg, 'risk_rate') else cfg.risk_base
        self.risk_unit = np.asarray(rate * np.asarray(cfg.asset_lengths_m, float) * cfg.dt, float)
        self.c_ren = np.asarray(cfg.c_ren, float)
        self.gamma = float(cfg.gamma)
        mu_dt = np.broadcast_to(np.asarray(dyn.mu_dt, float), (N,))
        # epochs under renovation, by the env's float arithmetic (ceil(1/mu_dt) can be one
        # short, e.g. mu_dt = 0.1 needs 11; no instance in the repo is affected, 2026-10-26)
        self.dur = np.array([deterministic_duration(m) for m in mu_dt])
        d0 = np.asarray(root.d, float); h0 = np.asarray(root.h, float)
        ell0 = np.asarray(root.ell, float); nf0 = np.asarray(root.n_fail, float)
        self.lock = np.array([deterministic_duration(mu_dt[i], h0[i]) if h0[i] > 0 else 0
                              for i in range(N)])
        # random durations (D29): completion pmfs from h = 1 and from the root's h0
        self.random = durations_random(cfg)
        if self.random:
            self.f = [completion_pmf(cfg, i, 1.0, H) for i in range(N)]
            self.S = [survival(f) for f in self.f]
            self.f0 = [completion_pmf(cfg, i, float(h0[i]), H) if h0[i] > 0 else None
                       for i in range(N)]
            self.S0 = [survival(f) if f is not None else None for f in self.f0]
        self.carry = np.where((d0 >= d_fail) & (h0 == 0.0), nf0, 0.0)
        m = np.arange(1, H + 1, dtype=float)                                  # increments 1..H
        self.P_fresh = np.zeros((N, H + 1))        # P(fail after m increments | fresh), index m
        self.P_root = np.zeros((N, H + 1))         # P(fail after m increments | root belief)
        if self.markov:
            params = [_asset_params(cfg, i) for i in range(N)]
            for i in range(N):
                grid = _markov_grid(params[i], float(d0[i]))
                K_states = len(grid)
                step = 1.0 / params[i]['K']
                tgt = np.minimum(1.0, grid + step)
                tgt = np.where(tgt >= 1.0 - 1e-9, 1.0, tgt)
                ti = _nearest_bins(grid, tgt)
                failed = grid >= d_fail
                Ms = []
                for e in (0.0, 1.0):
                    pc = np.asarray(_markov_pc(params[i], grid, e), float)
                    M = np.zeros((K_states, K_states))
                    for g in range(K_states):
                        M[g, ti[g]] += pc[g]; M[g, g] += 1.0 - pc[g]
                    Ms.append(M)
                M0, M1 = Ms
                zero = int(_nearest_bins(grid, [0.0])[0]); rb = int(_nearest_bins(grid, [float(d0[i])])[0])
                b = np.zeros(K_states); b[zero] = 1.0
                for k in range(1, H + 1):
                    b = b @ M0
                    self.P_fresh[i, k] = float(b[failed].sum())
                Mroot = M1 if ell0[i] > 0.0 else M0
                b = np.zeros(K_states); b[rb] = 1.0
                for k in range(1, H + 1):
                    b = b @ Mroot
                    self.P_root[i, k] = float(b[failed].sum())
        else:
            a0 = np.asarray(dyn.a0, float); a1 = np.asarray(dyn.a1, float); beta = np.asarray(dyn.beta, float)
            for i in range(N):
                self.P_fresh[i, 1:] = blended_exceed(d_fail, m * a0[i], beta[i], alpha)
                a_root = a1[i] if ell0[i] > 0.0 else a0[i]
                self.P_root[i, 1:] = blended_exceed(d_fail - d0[i], m * a_root, beta[i], alpha)
        # expected failure counter after n free epochs since the cycle start: R[n] = sum_{m<=n} P(m)
        self.R_fresh = np.cumsum(self.P_fresh, axis=1)                        # (N, H+1), R[0] = 0
        self.R_root = np.cumsum(self.P_root, axis=1) + self.carry[:, None]
        self.gpow = self.gamma ** np.arange(H + 1)

    # ------------------------------------------------------------------
    # Random durations (D29): DP over the renovate-gene epochs
    # ------------------------------------------------------------------
    #
    # A column sends every free branch to "the first renovate gene at or after its start",
    # so a policy over random cycle starts is not representable; the DP is over the epoch
    # t of a renovate gene instead: W(t) = expected cost from a renovation started at t
    # (class-2 travel while it runs, then the fresh branch to the next gene t' and W(t')).
    # The next gene is assumed to find the asset free: branches still renovating at t'
    # (mass P(tau > t' - t)) are priced as if they had completed — exact when genes are
    # spaced beyond the duration support, an approximation for proposals otherwise
    # (acceptance is on the exact analytical fitness).

    def _psi(self, R: np.ndarray) -> np.ndarray:
        """Psi[L] = sum_{n=0}^{L} gamma^n R[n] (risk of a branch's first L+1 free epochs)."""
        return np.cumsum(self.gpow[:len(R)] * R)

    def _branch_rows(self, f: np.ndarray, t: int, ru: float, cum0: np.ndarray,
                     psi: np.ndarray):
        """Expected cost of the fresh branches after a renovation started at t (completion
        pmf f) up to a next gene at t' (vector over t' = t+1..H-1, risk at t' included) and
        for 'never again' (open to the horizon)."""
        H, g = self.H, self.gpow
        if H - t - 1 <= 0:                                        # no epoch after t
            return np.zeros(0), 0.0
        m = np.arange(1, H - t)                                   # completion offsets
        s = t + m                                                 # free from epoch s
        a = f[1:H - t] * g[s]                                     # f(s - t) gamma^s
        # risk: sum_s a_s ru Psi(t' - s), s <= t'  (convolution over the offset)
        conv = np.convolve(a, psi[:H - t - 1])[:H - t - 1] * ru  # index j <-> t' = t+1+j
        F = np.cumsum(f[1:H - t])                                 # P(tau <= t' - t)
        fc = np.cumsum(f[1:H - t] * cum0[s])                      # sum_{s<=t'} f cum0[s]
        tp = np.arange(t + 1, H)
        trav = cum0[tp] * F - fc                                  # class-0 travel s..t'-1
        rows = conv + trav
        # open: every branch runs to the horizon
        open_cost = float(np.dot(a, psi[H - 1 - s]) * ru + np.dot(f[1:H - t], cum0[H] - cum0[s]))
        return rows, open_cost

    def _column_random(self, i: int, lut: np.ndarray, return_value: bool = False):
        H, g = self.H, self.gpow
        ru = float(self.risk_unit[i]); c_ren = float(self.c_ren[i])
        tp0 = np.asarray(lut[0], float); tp2 = np.asarray(lut[2], float)
        cum0 = np.concatenate([[0.0], np.cumsum(g[:H] * tp0)])
        f, S = self.f[i], self.S[i]
        psi = self._psi(self.R_fresh[i][:H])
        W = np.zeros(H)
        nxt = np.full(H, -1, dtype=int)
        for t in range(H - 1, -1, -1):
            trav2 = float(np.dot(g[t:H] * S[:H - t], tp2[t:H]))
            best, arg = np.inf, -1
            if t < H - 1:
                rows, open_cost = self._branch_rows(f, t, ru, cum0, psi)
                cand = rows + g[t + 1:H] * c_ren + W[t + 1:H]
                j = int(np.argmin(cand))
                best, arg = open_cost, -1
                if cand[j] < best - 1e-9 * max(1.0, abs(best)):
                    best, arg = float(cand[j]), t + 1 + j
            else:
                best = 0.0
            W[t] = trav2 + best
            nxt[t] = arg
        # root
        col = np.full(H, _NONE, dtype=np.uint8)
        if self.f0[i] is not None:                       # root renovation in progress
            f0, S0 = self.f0[i], self.S0[i]
            value = float(np.dot(g[:H] * S0[:H], tp2[:H]))
            rows, open_cost = self._branch_rows(f0, 0, ru, cum0, psi)
            first = -1
            if rows.size:
                cand = rows + g[1:H] * c_ren + W[1:H]
                j = int(np.argmin(cand))
                if cand[j] < open_cost - 1e-9 * max(1.0, abs(open_cost)):
                    first = 1 + j
            value += float(cand[first - 1]) if first >= 0 else open_cost
        else:
            Rr = self.R_root[i][:H]
            risk_cum = np.cumsum(g[:H] * Rr) * ru                   # risk 0..t inclusive
            open_cost = float(risk_cum[H - 1] + cum0[H])
            cand = risk_cum + cum0[:H] + g[:H] * c_ren + W
            j = int(np.argmin(cand))
            first = j if cand[j] < open_cost - 1e-9 * max(1.0, abs(open_cost)) else -1
            value = float(cand[j]) if first >= 0 else open_cost
        t = first
        while t >= 0:
            col[t] = _RENOVATE
            t = int(nxt[t])
        return (col, value) if return_value else col

    def column_cost_random(self, i: int, col: np.ndarray, lut: np.ndarray) -> float:
        """The random-duration DP's objective for a given renovate-only column (genes are
        assumed to find the asset free) — for tests against simulate_analytical."""
        H, g = self.H, self.gpow
        ru = float(self.risk_unit[i]); c_ren = float(self.c_ren[i])
        tp0 = np.asarray(lut[0], float); tp2 = np.asarray(lut[2], float)
        cum0 = np.concatenate([[0.0], np.cumsum(g[:H] * tp0)])
        psi = self._psi(self.R_fresh[i][:H])
        genes = [int(t) for t in np.flatnonzero(np.asarray(col) == _RENOVATE)]

        def tail(f, t, rest):
            """Cost of the fresh branches after a renovation started at t, then the genes
            in ``rest``."""
            if t >= H - 1:
                return 0.0
            rows, open_cost = self._branch_rows(f, t, ru, cum0, psi)
            if not rest:
                return open_cost
            t2 = rest[0]
            return (rows[t2 - t - 1] + g[t2] * c_ren
                    + float(np.dot(g[t2:H] * self.S[i][:H - t2], tp2[t2:H]))
                    + tail(self.f[i], t2, rest[1:]))

        if self.f0[i] is not None:
            return float(np.dot(g[:H] * self.S0[i][:H], tp2[:H])) + tail(self.f0[i], 0, genes)
        Rr = self.R_root[i][:H]
        risk_cum = np.cumsum(g[:H] * Rr) * ru
        if not genes:
            return float(risk_cum[H - 1] + cum0[H])
        t1 = genes[0]
        return float(risk_cum[t1] + cum0[t1] + g[t1] * c_ren
                     + np.dot(g[t1:H] * self.S[i][:H - t1], tp2[t1:H])
                     + tail(self.f[i], t1, genes[1:]))

    def column(self, i: int, lut: np.ndarray) -> np.ndarray:
        """Belief-optimal renovate-only column for asset ``i``; ``lut`` (3, H) is the
        undiscounted per-class travel penalty (classes 0 and 2 are used)."""
        if self.random:
            return self._column_random(i, lut)
        H, g, D = self.H, self.gpow, int(self.dur[i])
        ru = float(self.risk_unit[i]); c_ren = float(self.c_ren[i])
        tp0 = np.asarray(lut[0], float); tp2 = np.asarray(lut[2], float)
        # prefix sums of the discounted class-0 / class-2 travel
        cum0 = np.concatenate([[0.0], np.cumsum(g[:H] * tp0)])
        cum2 = np.concatenate([[0.0], np.cumsum(g[:H] * tp2)])

        def cycle_cost(s: int, R: np.ndarray, s_ren: int | None, V_next: np.ndarray) -> float:
            """Cost from epoch s (asset free, failure counter path R[n] for n epochs since s)
            until the renovation at s_ren (None = never): discounted risk for the free epochs
            s..s_ren (inclusive: the renovation epoch is charged pre-decision), class-0 travel
            for s..s_ren-1, then c_ren + class-2 travel for the renovation, then V[s_ren + D]."""
            if s_ren is None:
                n = H - s
                risk = float(np.dot(g[s:H], R[:n]) * ru)
                return risk + (cum0[H] - cum0[s])
            n = s_ren - s
            risk = float(np.dot(g[s:s_ren + 1], R[:n + 1]) * ru)
            end = min(s_ren + D, H)
            return (risk + (cum0[s_ren] - cum0[s]) + g[s_ren] * c_ren + (cum2[end] - cum2[s_ren])
                    + (V_next[end] if end < H else 0.0))

        # V[s] = best cost-to-go from a FRESH free asset at epoch s
        V = np.zeros(H + 1); choice = np.full(H + 1, -1, dtype=int)
        Rf = self.R_fresh[i]
        for s in range(H - 1, -1, -1):
            best, arg = cycle_cost(s, Rf, None, V), -1
            # the cycle risk grows with the renovation epoch; candidate epochs s..H-1
            for s_ren in range(s, H):
                c = cycle_cost(s, Rf, s_ren, V)
                if c < best - 1e-9 * max(1.0, abs(best)):
                    best, arg = c, s_ren
            V[s], choice[s] = best, arg
        # root: locked, then fresh; or free with the root belief and inherited counter
        col = np.full(H, _NONE, dtype=np.uint8)
        lock = int(self.lock[i])
        if lock > 0:
            s = min(lock, H)                  # NONE while locked (class 2 travel is sunk)
        else:
            Rr = self.R_root[i]
            best, arg = cycle_cost(0, Rr, None, V), -1
            for s_ren in range(0, H):
                c = cycle_cost(0, Rr, s_ren, V)
                if c < best - 1e-9 * max(1.0, abs(best)):
                    best, arg = c, s_ren
            if arg < 0:
                return col
            col[arg] = _RENOVATE
            s = arg + D
        while s < H:
            arg = int(choice[s])
            if arg < 0:
                break
            col[arg] = _RENOVATE
            s = arg + D
        return col

    def column_cost(self, i: int, col: np.ndarray, lut: np.ndarray) -> float:
        """Expected discounted maint + risk + lut travel of a renovate-only column
        (the DP's own objective) — for tests against simulate_analytical."""
        H, g = self.H, self.gpow
        ru = float(self.risk_unit[i]); c_ren = float(self.c_ren[i]); D = int(self.dur[i])
        tp0 = np.asarray(lut[0], float); tp2 = np.asarray(lut[2], float)
        total = 0.0
        s = int(self.lock[i])
        total += float(np.dot(g[:s], tp2[:s]))
        R = self.R_root[i] if self.lock[i] == 0 else self.R_fresh[i]
        k = s; n = 0
        while k < H:
            if col[k] == _RENOVATE:
                total += g[k] * (ru * R[n] + c_ren)
                end = min(k + D, H)
                total += float(np.dot(g[k:end], tp2[k:end]))
                k = end; n = 0; R = self.R_fresh[i]
            else:
                total += g[k] * (ru * R[n] + tp0[k])
                k += 1; n += 1
        return total
