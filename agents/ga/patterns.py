"""Closure-pattern store, cost cache, and optimistic bounds (DESIGN.md §2.3).

The travel term of this MDP is a pure function g(kappa) of the ternary
per-asset closure pattern (env/travel_model.py) with constant demand, so exact
solves are cached *globally* — shared across individuals, generations,
re-optimization rounds and (within a worker process) episodes. This is the
direct analog of the PLBE paper's ``S_eval`` scenario memory (Bosch, Rogetzer,
van Heeswijk & Mes, "Progressive Lower Bound Evaluation for Urban Road
Renovation Scheduling", arXiv:2602.15554): there a schedule's travel delay
decomposes into per-period closure-set simulations; here a plan's travel cost
decomposes into per-(scenario, epoch) pattern costs.

Optimistic estimates for uncached patterns combine two training-free bounds:

* **F1 additive** — sum of per-asset single-closure marginals. Documented to
  under-estimate exact travel on sf20 (measured 1.34x super-additive synergy;
  docs/rl_underperformance_action_plan.md), i.e. optimistic.
* **Subset-max** — the paper's CostliestSubsetHeuristic: the max exact cost over
  cached patterns componentwise dominated by the query (severity order
  0 nominal < 1 restricted < 2 renovating). Valid under monotonicity of g in
  closure severity; requires no training and tightens as the cache grows.

Both are heuristic-optimistic, not proven (Braess-type anomalies can flip the
sign); the paper measured 0.19-0.48 % false prunes under comparable bounds and
accepted them. ``GAConfig.prune_margin_frac`` buys slack if ever needed.
"""
from __future__ import annotations

import numpy as np


class PatternTable:
    """Append-only registry of closure patterns kappa (N,) uint8 -> stable int id.

    Id 0 is always the all-nominal pattern, whose travel cost is exactly 0 by
    the EVH baseline definition — it is never solved.
    """

    def __init__(self, n_assets: int):
        self.n_assets = int(n_assets)
        zero = np.zeros(self.n_assets, dtype=np.uint8)
        self._ids: dict[bytes, int] = {zero.tobytes(): 0}
        self._rows: list[np.ndarray] = [zero]

    def __len__(self) -> int:
        return len(self._rows)

    def id_for(self, row: np.ndarray) -> int:
        key = row.tobytes()
        gid = self._ids.get(key)
        if gid is None:
            gid = len(self._rows)
            self._ids[key] = gid
            self._rows.append(np.array(row, dtype=np.uint8, copy=True))
        return gid

    def row(self, gid: int) -> np.ndarray:
        return self._rows[gid]

    def rows(self, gids: np.ndarray) -> np.ndarray:
        """(len(gids), N) uint8 matrix of the requested patterns."""
        return np.stack([self._rows[g] for g in gids])


class PatternCostCache:
    """g(kappa) values by pattern id, at the search fidelity, plus bounds.

    ``solver`` is any TravelCostModel (env/travel_model.py) — ExactTravel for
    ``search_fidelity='exact'``, AdditiveTravel for ``'additive'`` (where the
    bound equals the value and PLBE degenerates to plain evaluation).
    """

    def __init__(self, table: PatternTable, solver, f1_model,
                 use_subset_max: bool = True, subset_scan_cap: int = 4096):
        self.table = table
        self.solver = solver
        self.f1 = f1_model
        self.use_subset_max = bool(use_subset_max)
        self.subset_scan_cap = int(subset_scan_cap)
        self._values: dict[int, float] = {0: 0.0}   # all-nominal is exactly 0
        self.n_solves = 0

    # ------------------------------------------------------------------
    # Exact values
    # ------------------------------------------------------------------

    def has(self, gid: int) -> bool:
        return gid in self._values

    def value(self, gid: int) -> float:
        return self._values[gid]

    def solve(self, gid: int) -> float:
        """Exact-solve one pattern at the search fidelity and cache it."""
        v = self._values.get(gid)
        if v is None:
            v = float(self.solver.cost_from_config(self.table.row(gid)))
            self._values[gid] = v
            self.n_solves += 1
        return v

    # ------------------------------------------------------------------
    # Optimistic bounds for uncached patterns
    # ------------------------------------------------------------------

    def bounds(self, gids: np.ndarray) -> np.ndarray:
        """Optimistic estimate g_hat for each pattern id (len(gids),).

        Cached ids return their exact value; uncached ids return
        max(F1 additive, subset-max over the cached set).
        """
        gids = np.asarray(gids, dtype=int)
        out = np.empty(len(gids), dtype=float)
        missing_pos = []
        for k, g in enumerate(gids):
            v = self._values.get(int(g))
            if v is None:
                missing_pos.append(k)
            else:
                out[k] = v
        if not missing_pos:
            return out
        miss = np.array(missing_pos, dtype=int)
        rows = self.table.rows(gids[miss])                      # (M, N)
        est = self.f1.cost_from_config_batch(rows)              # (M,)
        if self.use_subset_max and len(self._values) > 1:
            est = np.maximum(est, self._subset_max(rows))
        out[miss] = est
        return out

    def _subset_max(self, rows: np.ndarray) -> np.ndarray:
        """max{ cached value of kappa' : kappa' <= kappa componentwise }.

        The all-nominal pattern (value 0) dominates nothing... is dominated by
        everything, so the bound is always >= 0. Scans at most
        ``subset_scan_cap`` cached patterns (most recently cached first — the
        recent ones are the ones the current population produces).
        """
        gids = [g for g in self._values.keys() if g != 0]
        if not gids:
            return np.zeros(len(rows))
        if len(gids) > self.subset_scan_cap:
            gids = gids[-self.subset_scan_cap:]
        K = self.table.rows(np.asarray(gids))                   # (P, N)
        v = np.array([self._values[g] for g in gids])           # (P,)
        out = np.zeros(len(rows))
        # Chunk the (M, P, N) broadcast to bound memory.
        chunk = max(1, int(4_000_000 // max(K.shape[0] * K.shape[1], 1)))
        for s in range(0, len(rows), chunk):
            q = rows[s:s + chunk]                               # (m, N)
            dom = (K[None, :, :] <= q[:, None, :]).all(axis=2)  # (m, P)
            vals = np.where(dom, v[None, :], -np.inf).max(axis=1)
            out[s:s + chunk] = np.maximum(vals, 0.0)
        return out
