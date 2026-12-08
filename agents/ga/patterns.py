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

    # Rows live in ONE growing uint8 matrix (capacity doubling) instead of one small
    # ndarray per pattern (2026-11-13): ~274 -> ~140 B per pattern. Under random
    # durations every enumerated pattern is registered (millions per episode), and the
    # table is pickled into every t=0 snapshot that each eval worker loads, so this was
    # a main term of the syn5/syn7 MA1 OOM kills. Ids, keys and order are unchanged.

    def __init__(self, n_assets: int):
        self.n_assets = int(n_assets)
        zero = np.zeros(self.n_assets, dtype=np.uint8)
        self._ids: dict[bytes, int] = {zero.tobytes(): 0}
        self._buf = np.zeros((1024, self.n_assets), dtype=np.uint8)
        self._n = 1

    def __setstate__(self, state):
        """Old pickles (snapshots written before 2026-11-13) store ``_rows`` as a list."""
        rows = state.pop('_rows', None)
        self.__dict__.update(state)
        if rows is not None:
            n = len(rows)
            self._buf = np.zeros((max(1024, n), self.n_assets), dtype=np.uint8)
            if n:
                self._buf[:n] = np.stack(rows)
            self._n = n

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_buf'] = self._buf[:self._n].copy()       # no spare capacity in pickles
        return state

    def __len__(self) -> int:
        return self._n

    def id_for(self, row: np.ndarray) -> int:
        key = row.tobytes()
        gid = self._ids.get(key)
        if gid is None:
            gid = self._n
            if gid >= self._buf.shape[0]:
                grown = np.zeros((2 * self._buf.shape[0], self.n_assets), dtype=np.uint8)
                grown[:gid] = self._buf[:gid]
                self._buf = grown
            self._buf[gid] = row
            self._ids[key] = gid
            self._n = gid + 1
        return gid

    def ids_for(self, rows: np.ndarray) -> np.ndarray:
        return np.array([self.id_for(r) for r in np.asarray(rows, dtype=np.uint8)],
                        dtype=np.int64)

    def row(self, gid: int) -> np.ndarray:
        if not 0 <= gid < self._n:
            raise IndexError(gid)
        return self._buf[gid].copy()

    def rows(self, gids: np.ndarray) -> np.ndarray:
        """(len(gids), N) uint8 matrix of the requested patterns."""
        g = np.asarray(gids, dtype=np.int64).reshape(-1)
        if g.size and (g.min() < 0 or g.max() >= self._n):
            raise IndexError('pattern id out of range')
        return self._buf[g] if g.size else np.zeros((0, self.n_assets), dtype=np.uint8)

    def compact(self, keep: np.ndarray) -> np.ndarray:
        """Keep only the patterns ``keep`` (id 0 always kept), renumbered 0..k-1 in their
        current order. Returns old -> new ids (-1 for dropped). The caller must remap or
        drop every structure holding old ids (``PatternCostCache.compact_table``)."""
        keep = np.unique(np.concatenate([[0], np.asarray(keep, dtype=np.int64)]))
        remap = np.full(self._n, -1, dtype=np.int64)
        remap[keep] = np.arange(keep.size)
        rows = self._buf[keep]
        self._buf = np.zeros((max(1024, 2 * keep.size), self.n_assets), dtype=np.uint8)
        self._buf[:keep.size] = rows
        self._n = int(keep.size)
        # filter the existing dict: keeps each key's original bytes (callers may register
        # rows of another dtype) and its insertion order
        self._ids = {k: int(remap[g]) for k, g in self._ids.items() if remap[g] >= 0}
        return remap


class PatternCostCache:
    """g(kappa) values by pattern id at the search fidelity, plus estimates.

    ``solver`` is any TravelCostModel (env/travel_model.py) — ExactTravel for
    ``search_fidelity='exact'``, AdditiveTravel for ``'additive'``.
    ``surrogate`` is a PatternQuantileSurrogate (or None: unseen patterns are
    then always bounded by 0 — plain evaluation with cutoff-only pruning).
    """

    def __init__(self, table: PatternTable, solver, surrogate=None, pricer=None,
                 ape_window: int = 200, audit_every: int = 10):
        self.table = table
        self.solver = solver
        self.surrogate = surrogate          # PLBE pruning bound (optimistic quantile)
        # F2 pricing model (2026-10-18, Robbert): a median-quantile surrogate used by the
        # per-asset DPs to price unseen closure patterns once it is accurate enough. Its
        # accuracy is measured ONLINE: every exact solve of a pattern the pricer had a
        # prediction for contributes |pred - exact| / exact to a rolling window, so the
        # MAPE is out-of-sample and keeps updating while the pricer is deployed (the
        # descent's acceptance still solves candidates exactly).
        self.pricer = pricer
        from collections import deque
        self.recent_ape = deque(maxlen=int(ape_window))
        # Deployment monitoring (smoke of 2026-10-18: once open, the gate never closed
        # during seeding because the DPs stopped solving exactly, so the MAPE window froze
        # on the easy early patterns while the pricer mispriced the dense later ones):
        #   * audit -- every ``audit_every``-th unseen pattern a price() call would predict
        #     is solved exactly instead (scored, cached), so the MAPE keeps measuring the
        #     deployed pricer;  0 = no audit.
        #   * support guard -- a pattern with more non-nominal assets than any pattern the
        #     pricer was fitted on is outside the training support and is solved exactly.
        self.audit_every = int(audit_every)
        self.n_priced = 0                   # pricer predictions served (misses, not cached)
        self.n_audit = 0                    # exact solves taken by the audit / support guard
        self.pricer_support = 0             # max non-nominal count in the pricer's training rows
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
            pred = None
            if self.pricer is not None and self.pricer.trained:
                pred = float(self.pricer.predict(self.table.row(gid))[0])
            v = float(self.solver.cost_from_config(self.table.row(gid)))
            self._values[gid] = v
            self.n_solves += 1
            if pred is not None and v > 0.0:
                self.recent_ape.append(abs(pred - v) / v)
            self.refit_if_due()
        return v

    def compact_table(self) -> int:
        """Drop the table's unsolved patterns and renumber the solved ones (2026-11-13).

        Under random durations every enumerated pattern is registered, but only the solved
        ones (the keys of ``_values``) carry information across rounds; the rest are ids of
        candidates that were bounded or discarded. Solved patterns keep their relative order
        and their insertion order in ``_values`` (the surrogates' training order). The caller
        must drop every other structure holding old ids (the analytical-random pattern
        memo; a round's population is rebuilt from genomes). Returns the rows dropped."""
        before = len(self.table)
        keep = np.fromiter(self._values.keys(), dtype=np.int64, count=len(self._values))
        remap = self.table.compact(keep)
        self._values = {int(remap[g]): v for g, v in self._values.items()}
        return before - len(self.table)

    def training_data(self) -> tuple[np.ndarray, np.ndarray]:
        gids = np.array([g for g in self._values if g != 0], dtype=np.int64)
        if len(gids) == 0:
            return np.zeros((0, self.table.n_assets), np.uint8), np.zeros(0)
        return self.table.rows(gids), np.array([self._values[g] for g in gids])

    # ------------------------------------------------------------------
    # Surrogate maintenance (paper: refit every +interval simulations)
    # ------------------------------------------------------------------

    def refit_if_due(self, force: bool = False) -> bool:
        """(Re)fit the pruning surrogate and the pricer when their retrain intervals
        have elapsed (each on its own schedule). Returns True if the pruning
        surrogate was fitted (the historical return value)."""
        n_train = len(self._values) - 1
        rows = vals = None
        fitted_surrogate = False
        for m in (self.surrogate, self.pricer):
            if m is None or n_train < m.min_train:
                continue
            if not force and m.trained and (self.n_solves - m.last_fit_solves) < m.retrain_interval:
                continue
            if rows is None:
                rows, vals = self.training_data()
            if m.fit(rows, vals):
                m.last_fit_solves = self.n_solves
                fitted_surrogate = fitted_surrogate or (m is self.surrogate)
                if m is self.pricer:
                    self.pricer_support = int((rows != 0).sum(axis=1).max())
        return fitted_surrogate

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

    # ------------------------------------------------------------------
    # F2 pricing with a deployment gate
    # ------------------------------------------------------------------

    def price(self, gids: np.ndarray) -> np.ndarray:
        """Price per pattern id: cached exact value, else the pricer's prediction --
        except for the audit sample (every ``audit_every``-th prediction) and patterns
        outside the pricer's training support, which are solved exactly (and scored)."""
        gids = np.asarray(gids, dtype=int)
        out = np.zeros(len(gids), dtype=float)
        miss = []
        for k, g in enumerate(gids):
            v = self._values.get(int(g))
            if v is None:
                miss.append(k)
            else:
                out[k] = v
        if miss:
            if self.pricer is None or not self.pricer.trained:
                raise RuntimeError("pricer not trained — check pricer_ready() first")
            idx = np.array(miss, dtype=int)
            rows = self.table.rows(gids[idx])
            n_nonnominal = (rows != 0).sum(axis=1)
            predict = np.zeros(len(idx), dtype=bool)
            for j, (k, g) in enumerate(zip(idx, gids[idx])):
                outside = self.pricer_support > 0 and n_nonnominal[j] > self.pricer_support
                audit = self.audit_every > 0 and (self.n_priced % self.audit_every) == 0
                self.n_priced += 1
                if outside or audit:
                    out[k] = self.solve(int(g))             # exact, cached, APE scored
                    self.n_audit += 1
                else:
                    predict[j] = True
            if predict.any():
                out[idx[predict]] = self.pricer.predict(rows[predict])
        return out

    @property
    def pricer_mape(self):
        """Rolling out-of-sample MAPE of the pricer over the last ``ape_window`` scored
        solves; None until the window is full (opening the gate on a handful of early
        predictions let a one-seed surrogate misprice the next seeds, 2026-10-18)."""
        if len(self.recent_ape) < self.recent_ape.maxlen:
            return None
        return float(np.mean(self.recent_ape))

    def pricer_ready(self, gate_mape: float) -> bool:
        """Deployment gate: trained AND rolling MAPE below ``gate_mape``."""
        m = self.pricer_mape
        return (self.pricer is not None and self.pricer.trained and m is not None
                and m < float(gate_mape))
