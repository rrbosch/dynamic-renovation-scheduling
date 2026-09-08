"""Closure-pattern store and exact-cost cache with surrogate estimates (DESIGN.md §2.3).

The travel term of this MDP is a pure function g(kappa) of the ternary
per-asset closure pattern (env/travel_model.py) with constant demand, so exact
solves are cached *globally* — shared across individuals, generations,
re-optimization rounds and (within a worker process) episodes. This is the
direct analog of the PLBE paper's ``S_eval`` scenario memory (Bosch, Rogetzer,
van Heeswijk & Mes, arXiv:2602.15554): there a schedule's travel delay
decomposes into per-period closure-set simulations; here a plan's travel cost
decomposes into per-(scenario, epoch) pattern costs.

Estimates for uncached patterns come from the paper's XGBoost quantile
regressor (agents/ga/surrogate.py, pinball loss alpha = 0.2) trained on the
cache and refit every +N exact solves; before the first fit every unseen
pattern is bounded by the all-nominal baseline (0), exactly as the paper's
pre-regressor rule. (The former F1-additive / subset-max bounds were retired
2026-09-08 — the surrogate dominated them in the paper's ablations.)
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

    def ids_for(self, rows: np.ndarray) -> np.ndarray:
        return np.array([self.id_for(r) for r in np.asarray(rows, dtype=np.uint8)],
                        dtype=np.int64)

    def row(self, gid: int) -> np.ndarray:
        return self._rows[gid]

    def rows(self, gids: np.ndarray) -> np.ndarray:
        """(len(gids), N) uint8 matrix of the requested patterns."""
        return np.stack([self._rows[g] for g in gids])


class PatternCostCache:
    """g(kappa) values by pattern id at the search fidelity, plus estimates.

    ``solver`` is any TravelCostModel (env/travel_model.py) — ExactTravel for
    ``search_fidelity='exact'``, AdditiveTravel for ``'additive'``.
    ``surrogate`` is a PatternQuantileSurrogate (or None: unseen patterns are
    then always bounded by 0 — plain evaluation with cutoff-only pruning).
    """

    def __init__(self, table: PatternTable, solver, surrogate=None):
        self.table = table
        self.solver = solver
        self.surrogate = surrogate
        self._values: dict[int, float] = {0: 0.0}   # all-nominal is exactly 0
        self.n_solves = 0

    # ------------------------------------------------------------------
    # Exact values
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._values)

    def has(self, gid: int) -> bool:
        return gid in self._values

    def value(self, gid: int) -> float:
        return self._values[gid]

    def solve(self, gid: int) -> float:
        """Exact-solve one pattern at the search fidelity, cache it, and refit
        the surrogate when its retrain interval has elapsed."""
        v = self._values.get(gid)
        if v is None:
            v = float(self.solver.cost_from_config(self.table.row(gid)))
            self._values[gid] = v
            self.n_solves += 1
            self.refit_if_due()
        return v

    def training_data(self) -> tuple[np.ndarray, np.ndarray]:
        gids = np.array([g for g in self._values if g != 0], dtype=np.int64)
        if len(gids) == 0:
            return np.zeros((0, self.table.n_assets), np.uint8), np.zeros(0)
        return self.table.rows(gids), np.array([self._values[g] for g in gids])

    # ------------------------------------------------------------------
    # Surrogate maintenance (paper: refit every +interval simulations)
    # ------------------------------------------------------------------

    def refit_if_due(self, force: bool = False) -> bool:
        s = self.surrogate
        if s is None:
            return False
        n_train = len(self._values) - 1
        if n_train < s.min_train:
            return False
        if not force and s.trained and \
                (self.n_solves - s.last_fit_solves) < s.retrain_interval:
            return False
        rows, vals = self.training_data()
        ok = s.fit(rows, vals)
        if ok:
            s.last_fit_solves = self.n_solves
        return ok

    # ------------------------------------------------------------------
    # Estimates for uncached patterns
    # ------------------------------------------------------------------

    def bounds(self, gids: np.ndarray) -> np.ndarray:
        """Estimate g_hat for each pattern id (len(gids),): cached ids return
        their exact value; uncached ids the surrogate's quantile prediction
        (0 before the first fit)."""
        gids = np.asarray(gids, dtype=int)
        out = np.zeros(len(gids), dtype=float)
        missing_pos = []
        for k, g in enumerate(gids):
            v = self._values.get(int(g))
            if v is None:
                missing_pos.append(k)
            else:
                out[k] = v
        if missing_pos and self.surrogate is not None and self.surrogate.trained:
            miss = np.array(missing_pos, dtype=int)
            out[miss] = self.surrogate.predict(self.table.rows(gids[miss]))
        return out

    def surrogate_trained(self) -> bool:
        return self.surrogate is not None and self.surrogate.trained
