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
from agents.ga.scenarios import Dynamics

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
        self.dur = np.array([int(np.ceil(1.0 / m - 1e-12)) for m in mu_dt])     # epochs under renovation
        d0 = np.asarray(root.d, float); h0 = np.asarray(root.h, float)
        ell0 = np.asarray(root.ell, float); nf0 = np.asarray(root.n_fail, float)
        self.lock = np.array([int(np.ceil(h0[i] / mu_dt[i] - 1e-12)) if h0[i] > 0 else 0
                              for i in range(N)])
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

    def column(self, i: int, lut: np.ndarray) -> np.ndarray:
        """Belief-optimal renovate-only column for asset ``i``; ``lut`` (3, H) is the
        undiscounted per-class travel penalty (classes 0 and 2 are used)."""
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
