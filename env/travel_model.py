"""Travel-cost models — the multi-fidelity TravelCostModel abstraction.

Roadmap step 1 of docs/surrogate_tap_integration.md (§4, §8). The MDP's only
expensive cost component is C_travel = g(κ), where κ is the ternary per-asset
closure configuration (0 = nominal, 1 = restricted, 2 = renovating; renovation
dominates restriction). Every fidelity level is therefore a function of κ, and
this module's abstraction is built around that:

    F1  AdditiveTravel   — sum of per-asset single-closure marginals (no synergy)
    F2  SurrogateTravel  — XGBoost regressor extra-veh-hours(κ), trained ON-POLICY
                           from an append-only label store of exact solves
    F3  ExactTravel      — TAP solve (identical to InfraEnv's exact travel path)

Key invariants (report §4):
  * Labels are physical extra vehicle-hours (fidelity-agnostic); € scaling
    (tcf · vot · dt · 365) is applied on output.
  * The surrogate never overrides known truth: exactly-labeled configs and the
    all-nominal config short-circuit to their exact values.
  * Evaluation-phase exact solves must never enter the label store — enforce
    via `make_label_sink(..., exclude_phases=("evaluation",))`.
  * Everything is deterministic given the run: seeded fits, insertion-ordered
    stores, deterministic demand-rule tie-breaks. No wall-clock, no global rng.

This module deliberately imports nothing from env.mdp / env.tap (numpy only),
so env.mdp can import it without circularity.
"""
from __future__ import annotations

import os
import pickle
from abc import ABC, abstractmethod

import numpy as np


# ---------------------------------------------------------------------------
# Closure configuration κ
# ---------------------------------------------------------------------------

def closure_config(state) -> np.ndarray:
    """Ternary per-asset closure config κ, shape (N,) uint8.

    0 = nominal, 1 = load-restricted, 2 = under renovation. Renovation takes
    precedence over restriction (mirrors InfraEnv._effective_capacities).
    Accepts any object with `.h` and `.ell` arrays (duck-typed State).
    """
    under_ren = state.h > 0
    return np.where(under_ren, 2, np.where(state.ell > 0, 1, 0)).astype(np.uint8)


# Relative-gap tolerance of the nominal (no-closure) baseline solve. The baseline is one
# constant subtracted from every travel cost, so its convergence error is a constant
# per-step bias: a cold Barcelona solve at 1e-2 reads 1,369,777 veh-min vs 1,365,513 at
# 1e-3 (-1.395 M EUR/step on every strict-tolerance step at tcf 10). The baseline is now
# always solved at least this strictly, whatever tolerance the TAP was built or later set
# at (bug found 2026-11-08, fixed 2026-12-08). 1e-3 = the strict evaluation default, so
# every env built at the strict default keeps its old baseline bit-identically (1e-5
# differs by +207 veh-min, 0.2 % of an episode, inside the 1e-3 solver noise).
BASELINE_REL_GAP = 1e-3


def nominal_baseline_tstt(network, tap_fn, rel_gap: float = BASELINE_REL_GAP) -> float:
    """Total system travel time (veh-min) at nominal capacities, solved at `rel_gap`
    (or the solver's own tolerance if that is stricter). The solver's tolerance is
    restored afterwards; solvers without set_rel_gap (NullTAP) solve as they are."""
    cur = getattr(tap_fn, 'rel_gap_tol', None)
    switch = cur is not None and hasattr(tap_fn, 'set_rel_gap') and float(cur) > rel_gap
    if switch:
        tap_fn.set_rel_gap(float(rel_gap))
    try:
        flows = tap_fn.solve(network.nominal_capacities)
    finally:
        if switch:
            tap_fn.set_rel_gap(float(cur))
    tt = network.free_flow_tt * (
        1.0 + network.bpr_beta
        * (flows / np.maximum(network.nominal_capacities, 1e-9)) ** network.bpr_nu
    )
    return float(np.sum(flows * tt))


def capacities_from_config(network, kappa: np.ndarray,
                           eta_ren: float, eta_load: float) -> np.ndarray:
    """Effective edge capacities (E,) for a closure config κ.

    Identical semantics to InfraEnv._effective_capacities: assets under
    renovation get eta_ren · c_e, restricted assets eta_load · c_e, applied to
    every directed edge of the asset's bidirectional link. Assignment from
    nominal (not *=) is robust to repeated edge indices.
    """
    nominal = network.nominal_capacities
    caps = nominal.copy()

    factor = np.ones(network.n_assets)
    factor[kappa == 1] = eta_load
    factor[kappa == 2] = eta_ren

    asset_edges = network.asset_edges
    if asset_edges is None:                      # legacy single-edge fallback
        asset_edges = network.asset_indices[:, None]
    for col in range(asset_edges.shape[1]):
        e = asset_edges[:, col]
        caps[e] = nominal[e] * factor

    return caps


# ---------------------------------------------------------------------------
# Abstraction
# ---------------------------------------------------------------------------

class TravelCostModel(ABC):
    """C_travel(κ) at some fidelity. All costs are € (tcf/vot/dt-scaled),
    exactly what InfraEnv.travel_cost returns."""

    fidelity: str = '?'

    @abstractmethod
    def cost_from_config(self, kappa: np.ndarray) -> float:
        """c_travel (€) for one closure config κ, shape (N,)."""

    def cost_from_config_batch(self, kappas: np.ndarray) -> np.ndarray:
        """c_travel (€) for a batch of configs, shape (B, N) -> (B,).
        Default implementation loops; subclasses override where vectorization
        pays (SurrogateTravel: one XGBoost predict for the whole batch)."""
        return np.array([self.cost_from_config(k) for k in kappas], dtype=float)

    # -- State-facing convenience (duck-typed s_post) --------------------

    def travel_cost(self, s_post) -> float:
        return self.cost_from_config(closure_config(s_post))

    def travel_cost_batch(self, states) -> np.ndarray:
        return self.cost_from_config_batch(
            np.stack([closure_config(s) for s in states]))

    # -- Checkpointing (models with no mutable state need none) ----------

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass


# ---------------------------------------------------------------------------
# F3 — ExactTravel
# ---------------------------------------------------------------------------

class ExactTravel(TravelCostModel):
    """Exact TAP-based travel cost — bit-identical to InfraEnv's exact path."""

    fidelity = 'F3'

    def __init__(self, network, tap_fn, vot: float, traffic_cost_factor: float,
                 dt: float, eta_ren: float, eta_load: float,
                 baseline_travel_time: float | None = None):
        self.network = network
        self.tap_fn = tap_fn
        self.eta_ren = float(eta_ren)
        self.eta_load = float(eta_load)
        self.vot = float(vot)
        self.traffic_cost_factor = float(traffic_cost_factor)
        self.dt = float(dt)
        if baseline_travel_time is None:
            baseline_travel_time = nominal_baseline_tstt(network, tap_fn)
        self._baseline = float(baseline_travel_time)

    @classmethod
    def from_env(cls, env) -> 'ExactTravel':
        """Build from an InfraEnv, reusing its precomputed baseline."""
        cfg = env.config
        return cls(env.network, env.tap_fn, cfg.vot, cfg.traffic_cost_factor,
                   cfg.dt, cfg.eta_ren, cfg.eta_load,
                   baseline_travel_time=env._c_travel_baseline)

    def evh_from_config(self, kappa: np.ndarray) -> float:
        """Extra vehicle-hours over the nominal baseline (the label quantity)."""
        net = self.network
        caps = capacities_from_config(net, kappa, self.eta_ren, self.eta_load)
        flows = self.tap_fn.solve(caps)
        tt = net.free_flow_tt * (
            1.0 + net.bpr_beta * (flows / np.maximum(caps, 1e-9)) ** net.bpr_nu
        )
        return (float(np.sum(flows * tt)) - self._baseline) / 60.0

    def cost_from_config(self, kappa: np.ndarray) -> float:
        # Multiplication order matches InfraEnv.travel_cost exactly
        # (tcf · vot · evh · dt · 365) so results are bit-identical.
        return (self.traffic_cost_factor * self.vot
                * self.evh_from_config(kappa) * self.dt * 365)


# ---------------------------------------------------------------------------
# F1 — AdditiveTravel
# ---------------------------------------------------------------------------

class AdditiveTravel(TravelCostModel):
    """Naive-additive travel: sum of per-asset marginal single-closure costs
    (no super-additive synergy). LUT values are € — exactly the output of
    env.mdp.compute_additive_travel_lut — so no further scaling is applied.
    Equivalent to InfraEnv's `_additive_travel` mode."""

    fidelity = 'F1'

    def __init__(self, ct_ren: np.ndarray, ct_res: np.ndarray):
        self.ct_ren = np.asarray(ct_ren, dtype=float)
        self.ct_res = np.asarray(ct_res, dtype=float)

    def cost_from_config(self, kappa: np.ndarray) -> float:
        return float(np.sum(self.ct_ren[kappa == 2]) + np.sum(self.ct_res[kappa == 1]))

    def cost_from_config_batch(self, kappas: np.ndarray) -> np.ndarray:
        ren = (kappas == 2)
        res = (kappas == 1)
        return ren @ self.ct_ren + res @ self.ct_res


# ---------------------------------------------------------------------------
# F2 — SurrogateTravel
# ---------------------------------------------------------------------------

class SurrogateTravel(TravelCostModel):
    """XGBoost surrogate for extra vehicle-hours(κ), trained on-policy.

    Report §4.0 mechanics implemented here:
      * append-only label store (κ -> extra-veh-hours), insertion-ordered;
      * refit-from-scratch on the FULL store, seeded, gated by
        (min_labels, refit_every) — call `maybe_refit()` at deterministic
        points (episode boundaries) or `fit()` explicitly;
      * demand tracking: every cost query counts its κ; the x/y/z
        demand-driven labeling rule is served by `most_requested_unlabeled` /
        `label_top_requested(y)` (the every-x-episodes part is the caller's
        schedule) and `promote_after` (= z: a config is solved exactly once it
        has been requested z times; 0 disables);
      * truth short-circuits: labeled configs return their exact value; the
        all-nominal config returns 0.0 (exact by construction of the baseline);
      * `fallback` (another TravelCostModel, e.g. ExactTravel or
        AdditiveTravel) serves queries before the first fit.

    Feature sets (report §2.2): 'onehot' (G0) = per-asset renovation /
    restriction indicators only; 'engineered' (G1, default) additionally
    appends the additive-LUT sum (if a LUT is supplied) and closure counts.

    Target transform: extra-veh-hours are heavy-tailed (congestion spikes
    super-additively), and fitting them raw wastes the model's capacity on the
    tail. 'symlog' (default) fits sign(y)·log1p(|y|) and inverts on predict —
    on Sioux Falls N=20 this lifted ranking accuracy 0.89→0.95 and cut MAPE
    79%→17% at 3000 labels vs the raw target, and beats the additive baseline
    from ~300 labels instead of ~3000. The signed form stays safe for
    (Braess-type) negative extra travel. 'identity' fits the raw value.
    """

    fidelity = 'F2'

    # Packed demand-tracker value layout: count in the high bits, first-request
    # order in the low _ORDER_BITS (2^40 request-orders is far beyond any run).
    _ORDER_BITS = 40
    _ORDER_MASK = (1 << 40) - 1

    DEFAULT_XGB_PARAMS = {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'n_jobs': -1,
        'verbosity': 0,
    }

    def __init__(
        self,
        n_assets: int,
        vot: float,
        traffic_cost_factor: float,
        dt: float,
        additive_lut: tuple[np.ndarray, np.ndarray] | None = None,
        exact: ExactTravel | None = None,
        fallback: TravelCostModel | None = None,
        feature_set: str = 'engineered',
        target_transform: str = 'symlog',
        min_labels: int = 100,
        refit_every: int = 100,
        refit_growth: float = 0.1,
        promote_after: int = 0,
        max_tracked_requests: int = 200_000,
        seed: int = 0,
        xgb_params: dict | None = None,
    ):
        if feature_set not in ('onehot', 'engineered'):
            raise ValueError(f"feature_set must be 'onehot' or 'engineered', got {feature_set!r}")
        if target_transform not in ('identity', 'symlog'):
            raise ValueError(f"target_transform must be 'identity' or 'symlog', got {target_transform!r}")
        self.n_assets = int(n_assets)
        self.vot = float(vot)
        self.traffic_cost_factor = float(traffic_cost_factor)
        self.dt = float(dt)
        self._additive_lut = (
            (np.asarray(additive_lut[0], dtype=float), np.asarray(additive_lut[1], dtype=float))
            if additive_lut is not None else None
        )
        self._exact = exact
        self._fallback = fallback
        self.feature_set = feature_set
        self.target_transform = target_transform
        self.min_labels = int(min_labels)
        self.refit_every = int(refit_every)
        self.refit_growth = float(refit_growth)
        self.promote_after = int(promote_after)
        self.max_tracked_requests = int(max_tracked_requests)
        self.seed = int(seed)
        self.xgb_params = {**self.DEFAULT_XGB_PARAMS, **(xgb_params or {})}
        # Demand tracking on/off. Trainers pause it during evaluation (via
        # `pause_tracking`) so eval queries never count as demand and can never
        # trigger exact promotions — evaluation is post-mortem (report §4 rule 1).
        self.track_requests = True
        # Worker-delta bookkeeping (multi-processing; see __getstate__):
        # index into the label store at unpickle time — labels beyond it are
        # this worker's harvest, returned to the parent via collect_worker_delta.
        self._labels_at_unpickle = 0

        # Label store: append-only, insertion-ordered. _labels maps κ-bytes to
        # its row in the aligned (kappa, evh) arrays. Stored as ONE growing
        # uint8 matrix + float array (capacity-doubled) instead of a list of
        # tiny ndarrays — ~10x less RAM per label (~190 B → ~21 B), and the
        # store is pickled into every spawn-worker snapshot, so this bounds
        # worker memory too.
        self._labels: dict[bytes, int] = {}
        self._n_labels = 0
        self._label_kappa_buf = np.empty((0, self.n_assets), dtype=np.uint8)
        self._label_evh_buf = np.empty(0, dtype=np.float64)

        # Demand tracking — compact, bounded (post-mortem of exp0_surr, report
        # §9: three dicts + a redundant κ array cost ~343 B/config and grew
        # unboundedly to 24M keys → OOM). Now ONE dict:
        #     κ.tobytes()  →  (count << _ORDER_BITS) | first_request_order
        # The κ itself is recovered from the key via np.frombuffer. Only
        # UNLABELED configs are tracked (labeled ones short-circuit to their
        # exact value before counting, and labeling removes the entry — demand
        # only exists to pick what to label next). When the dict exceeds
        # `max_tracked_requests` (0 = unbounded) it is deterministically pruned
        # to the top half by (count desc, first-request order asc); the demand
        # distribution is heavily head-concentrated (measured: top 1% of
        # configs receive 87% of requests), so the pruned singleton tail
        # carries no signal for the top-y labeling rule.
        self._requests: dict[bytes, int] = {}
        self._req_next_order = 0          # monotone across prunes (checkpointed)

        self._model = None            # fitted xgboost.XGBRegressor
        self._n_fit_labels = 0        # store size at the last fit

    # ------------------------------------------------------------------
    # Multi-processing support (spawn workers; report §4.0 + §8 rules)
    #
    # Parallel semantics mirror the VFA's: the surrogate is FROZEN within a
    # collection batch (workers receive a prediction-only snapshot) and
    # updated between batches (the parent merges each worker's delta — new
    # labels from its env's exact solves + its demand counts — in episode
    # order, then runs the labeling/refit schedule). Deterministic given the
    # config, and invariant across n_workers > 1 (ordered merge over a
    # partition that does not depend on n_workers). n_workers == 1 streams
    # labels live instead (fresher; not bit-identical to the parallel path).
    # ------------------------------------------------------------------

    def __getstate__(self):
        """Pickle a worker-safe snapshot: the exact solver and any exact
        fallback are stripped (workers rebind to their own env via
        `attach_exact`), and the demand counters are RESET so a worker's
        counters are a pure delta for the parent to merge."""
        state = self.__dict__.copy()
        state['_exact'] = None
        if isinstance(self._fallback, ExactTravel):
            state['_fallback'] = None
            state['_fallback_was_exact'] = True
        else:
            state['_fallback_was_exact'] = False   # additive/None/custom: pickled as-is
        state['_requests'] = {}
        state['_req_next_order'] = 0
        # Ship the label store as trimmed arrays only; the κ→row index dict is
        # reconstructible and dominates the pickle otherwise (~2.5x size).
        n = self._n_labels
        state['_label_kappa_buf'] = self._label_kappa_buf[:n].copy()
        state['_label_evh_buf'] = self._label_evh_buf[:n].copy()
        state['_labels'] = None
        return state

    def __setstate__(self, state):
        state.setdefault('_fallback_was_exact', False)
        self.__dict__.update(state)
        if self._labels is None:                   # rebuild the index (not shipped)
            self._labels = {self._label_kappa_buf[i].tobytes(): i
                            for i in range(self._n_labels)}
        self._labels_at_unpickle = self.n_labels
        # Inside a process-pool worker the parallelism must stay at the
        # process layer: cap the model's predict threads (mirrors
        # dcl_trainer._init_worker).
        if self._model is not None:
            try:
                self._model.set_params(n_jobs=1)
            except Exception:
                pass

    def attach_exact(self, exact: ExactTravel) -> None:
        """Rebind the exact solver after unpickling in a worker (use the
        worker's own env/TAP so caches are shared: ExactTravel.from_env(env)).
        Restores an exact fallback if the parent had one."""
        self._exact = exact
        if getattr(self, '_fallback_was_exact', False) and self._fallback is None:
            self._fallback = exact

    def collect_worker_delta(self) -> dict:
        """Everything this worker learned since unpickling, for the parent's
        `merge_worker_delta`: labels harvested here (env exact solves,
        promotions) + the demand counts (counters start empty in workers)."""
        n0 = self._labels_at_unpickle
        return {
            'label_kappas': self._label_kappa_buf[n0:self._n_labels].copy(),
            'label_evh': self._label_evh_buf[n0:self._n_labels].copy(),
            'requests': dict(self._requests),
            'order_keys': sorted(self._requests,
                                 key=lambda k: self._requests[k] & self._ORDER_MASK),
        }

    def merge_worker_delta(self, delta: dict) -> None:
        """Merge one worker's delta into the master store. Call in episode
        order (ordered pool results) — first-request order for new configs is
        then the deterministic merge order."""
        for kappa, evh in zip(delta['label_kappas'], delta['label_evh']):
            self.add_label(kappa, evh)
        for key in delta['order_keys']:          # worker's first-request order
            if key in self._labels:
                continue                          # already labeled → not tracked
            self._bump(key, delta['requests'][key] >> self._ORDER_BITS)

    def _evh_to_cost(self, evh: float) -> float:
        # Same multiplication order as InfraEnv.travel_cost (bit-identical €).
        return self.traffic_cost_factor * self.vot * evh * self.dt * 365

    # -- Target transform (heavy-tailed evh → compressed fit space) ------

    def _transform(self, y: np.ndarray) -> np.ndarray:
        if self.target_transform == 'symlog':
            return np.sign(y) * np.log1p(np.abs(y))
        return y

    def _inverse_transform(self, p: np.ndarray) -> np.ndarray:
        if self.target_transform == 'symlog':
            return np.sign(p) * np.expm1(np.abs(p))
        return p

    # ------------------------------------------------------------------
    # Label store
    # ------------------------------------------------------------------

    @property
    def n_labels(self) -> int:
        return self._n_labels

    @property
    def fitted(self) -> bool:
        return self._model is not None

    def add_label(self, kappa: np.ndarray, extra_veh_hours: float) -> None:
        """Append one exact solve to the store (no-op for duplicates and for
        the all-nominal config, whose value is 0 by construction)."""
        kappa = np.asarray(kappa, dtype=np.uint8)
        if not kappa.any():
            return
        key = kappa.tobytes()
        if key in self._labels:
            return
        n = self._n_labels
        if n == len(self._label_evh_buf):            # grow capacity (doubling)
            cap = max(1024, 2 * n)
            kb = np.empty((cap, self.n_assets), dtype=np.uint8)
            eb = np.empty(cap, dtype=np.float64)
            kb[:n] = self._label_kappa_buf[:n]
            eb[:n] = self._label_evh_buf[:n]
            self._label_kappa_buf, self._label_evh_buf = kb, eb
        self._labels[key] = n
        self._label_kappa_buf[n] = kappa
        self._label_evh_buf[n] = float(extra_veh_hours)
        self._n_labels = n + 1
        # A labeled config leaves the demand tracker: demand exists only to
        # pick what to label next, and labeled queries short-circuit anyway.
        self._requests.pop(key, None)

    # ------------------------------------------------------------------
    # Demand tracking / demand-driven labeling
    # ------------------------------------------------------------------

    def _bump(self, key: bytes, add: int = 1) -> int:
        """Add `add` requests to `key` (inserting with the next order index if
        new, then enforcing the cap). Returns the new count."""
        packed = self._requests.get(key)
        if packed is None:
            self._requests[key] = (add << self._ORDER_BITS) | self._req_next_order
            self._req_next_order += 1
            if self.max_tracked_requests and \
                    len(self._requests) > self.max_tracked_requests:
                self._prune()
            return add
        self._requests[key] = packed + (add << self._ORDER_BITS)
        return (packed >> self._ORDER_BITS) + add

    def _prune(self) -> None:
        """Deterministically shrink the tracker to max_tracked_requests // 2,
        keeping the top entries by (count desc, first-request order asc). The
        order counter is monotone across prunes, so re-inserted keys sort after
        every surviving one — a pure function of the request sequence."""
        keep = max(1, self.max_tracked_requests // 2)
        top = sorted(self._requests.items(),
                     key=lambda kv: (-(kv[1] >> self._ORDER_BITS),
                                     kv[1] & self._ORDER_MASK))[:keep]
        self._requests = dict(top)

    def request_count(self, kappa: np.ndarray) -> int:
        """Current tracked request count for a config (0 if untracked/labeled)."""
        packed = self._requests.get(np.asarray(kappa, dtype=np.uint8).tobytes())
        return 0 if packed is None else packed >> self._ORDER_BITS

    def most_requested_unlabeled(self, y: int) -> list[np.ndarray]:
        """The y most-requested configs with no label yet, sorted by request
        count (desc), ties broken by first-request order (asc) — fully
        deterministic given the run. κ is decoded from the key itself."""
        keys = [k for k in self._requests if k not in self._labels]
        keys.sort(key=lambda k: (-(self._requests[k] >> self._ORDER_BITS),
                                 self._requests[k] & self._ORDER_MASK))
        return [np.frombuffer(k, dtype=np.uint8).copy() for k in keys[:y]]

    def label_top_requested(self, y: int) -> int:
        """Demand-driven labeling (the every-x-episodes/y rule): solve the y
        most-requested unlabeled configs exactly and add them to the store.
        Requires `exact`. Returns the number of labels added."""
        if self._exact is None:
            raise RuntimeError("label_top_requested requires an ExactTravel (`exact=`).")
        kappas = self.most_requested_unlabeled(y)
        for kappa in kappas:
            self.add_label(kappa, self._exact.evh_from_config(kappa))
        return len(kappas)

    def request_stats(self) -> tuple[int, int]:
        """(#tracked configs, #of those unlabeled) — diagnostics. Tracked
        configs are unlabeled by invariant; the two differ only transiently."""
        n_unlabeled = sum(1 for k in self._requests if k not in self._labels)
        return len(self._requests), n_unlabeled

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self) -> None:
        """Refit from scratch on the FULL label store (seeded, deterministic)."""
        import xgboost as xgb
        if self.n_labels < 2:
            raise RuntimeError(f"Need >= 2 labels to fit, have {self.n_labels}.")
        X = self._features(self._label_kappa_buf[:self._n_labels])
        y = self._transform(self._label_evh_buf[:self._n_labels]).astype(np.float32)
        self._model = xgb.XGBRegressor(random_state=self.seed, **self.xgb_params)
        self._model.fit(X, y)
        self._n_fit_labels = self.n_labels

    def maybe_refit(self) -> bool:
        """Refit iff the store passed min_labels and grew by
        >= max(refit_every, refit_growth * labels_at_last_fit) since the last
        fit (first fit at min_labels). The growth term makes refits log-spaced
        as the store grows — a refit-from-scratch on the FULL store costs
        O(n_labels), so a fixed absolute cadence turns quadratic over a long
        run (exp0_surr post-mortem: a ~600k-label store refit every 10
        episodes). Total refit cost is amortized O(n / refit_growth) fits.
        Call at deterministic points, e.g. episode boundaries. Returns True if
        a refit happened."""
        if self.n_labels < self.min_labels:
            return False
        if self._model is not None:
            needed = max(self.refit_every, self.refit_growth * self._n_fit_labels)
            if self.n_labels - self._n_fit_labels < needed:
                return False
        self.fit()
        return True

    # ------------------------------------------------------------------
    # Features (report §2.2 — G0 'onehot' / G1 'engineered')
    # ------------------------------------------------------------------

    def _features(self, kappas: np.ndarray) -> np.ndarray:
        """(B, N) uint8 -> (B, F) float32 feature matrix."""
        kappas = np.atleast_2d(kappas)
        ren = (kappas == 2).astype(np.float32)
        res = (kappas == 1).astype(np.float32)
        cols = [ren, res]
        if self.feature_set == 'engineered':
            if self._additive_lut is not None:
                ct_ren, ct_res = self._additive_lut
                additive = ren @ ct_ren.astype(np.float32) + res @ ct_res.astype(np.float32)
                cols.append(additive[:, None])
            cols.append(ren.sum(axis=1, keepdims=True))
            cols.append(res.sum(axis=1, keepdims=True))
        return np.concatenate(cols, axis=1, dtype=np.float32)

    # ------------------------------------------------------------------
    # Prediction / cost
    # ------------------------------------------------------------------

    def cost_from_config(self, kappa: np.ndarray) -> float:
        kappa = np.asarray(kappa, dtype=np.uint8)
        if not kappa.any():
            return 0.0                      # nominal network: exact by definition
        key = kappa.tobytes()
        # Labeled configs short-circuit to their exact value BEFORE counting:
        # demand only exists to pick what to label next.
        idx = self._labels.get(key)
        if idx is not None:
            return self._evh_to_cost(self._label_evh_buf[idx])
        # count = 0 when tracking is paused (evaluation): no demand recorded
        # and the promote rule (count >= promote_after > 0) can never fire.
        count = self._bump(key) if self.track_requests else 0
        if self._exact is not None and 0 < self.promote_after <= count:
            # z-rule: heavily-requested config graduates to an exact solve.
            evh = self._exact.evh_from_config(kappa)
            self.add_label(kappa, evh)
            return self._evh_to_cost(evh)
        if self._model is not None:
            X = self._features(kappa[None, :])
            return self._evh_to_cost(
                float(self._inverse_transform(self._model.predict(X).astype(np.float64))[0]))
        if self._fallback is not None:
            return self._fallback.cost_from_config(kappa)
        raise RuntimeError(
            "SurrogateTravel is not fitted and has no fallback. "
            "Add labels and fit(), or pass fallback=."
        )

    def cost_from_config_batch(self, kappas: np.ndarray) -> np.ndarray:
        """One XGBoost predict for the whole batch; per-row truth
        short-circuits (labels / nominal / promote rule) overwrite."""
        kappas = np.asarray(kappas, dtype=np.uint8)
        B = kappas.shape[0]
        out = np.empty(B, dtype=float)
        need_model = np.zeros(B, dtype=bool)

        for i in range(B):
            k = kappas[i]
            if not k.any():
                out[i] = 0.0
                continue
            key = k.tobytes()
            idx = self._labels.get(key)
            if idx is not None:               # labeled: exact value, no counting
                out[i] = self._evh_to_cost(self._label_evh_buf[idx])
                continue
            count = self._bump(key) if self.track_requests else 0
            if (self._exact is not None and self.promote_after > 0
                    and count >= self.promote_after):
                evh = self._exact.evh_from_config(k)
                self.add_label(k, evh)
                out[i] = self._evh_to_cost(evh)
            elif self._model is not None:
                need_model[i] = True
            elif self._fallback is not None:
                out[i] = self._fallback.cost_from_config(k)
            else:
                raise RuntimeError(
                    "SurrogateTravel is not fitted and has no fallback."
                )

        if need_model.any():
            X = self._features(kappas[need_model])
            evh = self._inverse_transform(self._model.predict(X).astype(np.float64))
            out[need_model] = [self._evh_to_cost(float(v)) for v in evh]
        return out

    def predict_evh(self, kappas: np.ndarray) -> np.ndarray:
        """RAW model predictions (extra veh-hours) for (B, N) closure configs
        — no label / nominal / promotion short-circuits, no demand counting.
        The held-out accuracy probe's entry point (requires a fitted model)."""
        if self._model is None:
            raise RuntimeError("predict_evh requires a fitted model")
        kappas = np.atleast_2d(np.asarray(kappas, dtype=np.uint8))
        X = self._features(kappas)
        return self._inverse_transform(self._model.predict(X).astype(np.float64))

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist model + label store + demand tracker (bounded by
        max_tracked_requests, so ~MBs — keeping it in checkpoints preserves
        bit-identical resume of the demand-labeling rules). `exact`/`fallback`
        are wiring, not state — reattached on reconstruction."""
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        n = self.n_labels
        payload = {
            'model': self._model,
            'label_kappas': self._label_kappa_buf[:n].copy(),
            'label_evh': self._label_evh_buf[:n].copy(),
            'requests': self._requests,
            'req_next_order': self._req_next_order,
            'n_fit_labels': self._n_fit_labels,
            'feature_set': self.feature_set,
            'target_transform': self.target_transform,
            'seed': self.seed,
        }
        # Atomic: temp + rename, so an interrupted write never leaves a
        # truncated file behind (exp0_surr post-mortem). Gzip-compressed since
        # 2026-09-14: the label store is a sparse uint8 (n_labels, N) matrix
        # (~150 MB raw at N=150 after a long TS phase) that compresses ~10x;
        # `load` accepts both the compressed and the legacy plain format.
        import gzip
        tmp = path + '.tmp'
        with gzip.open(tmp, 'wb', compresslevel=6) as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        import gzip
        with open(path, 'rb') as f:
            magic = f.read(2)
        opener = gzip.open if magic == bytes([0x1F, 0x8B]) else open   # gzip magic
        with opener(path, 'rb') as f:
            payload = pickle.load(f)
        self._model = payload['model']
        lk, le = payload['label_kappas'], payload['label_evh']
        if isinstance(lk, np.ndarray):
            self._label_kappa_buf = np.ascontiguousarray(lk, dtype=np.uint8)
            self._label_evh_buf = np.asarray(le, dtype=np.float64)
        else:                                        # legacy list-of-arrays format
            self._label_kappa_buf = (np.stack(lk).astype(np.uint8) if lk
                                     else np.empty((0, self.n_assets), dtype=np.uint8))
            self._label_evh_buf = np.asarray(le, dtype=np.float64)
        self._n_labels = len(self._label_evh_buf)
        self._labels = {self._label_kappa_buf[i].tobytes(): i
                        for i in range(self._n_labels)}
        if 'requests' in payload:
            self._requests = payload['requests']
            self._req_next_order = payload['req_next_order']
        else:
            # Legacy (exp0_surr-era) three-dict format: convert to the packed
            # layout, drop labeled keys, and enforce the current cap.
            counts, orders = payload['req_count'], payload['req_order']
            self._requests = {
                k: (counts[k] << self._ORDER_BITS) | orders[k]
                for k in counts if k not in self._labels
            }
            self._req_next_order = max(orders.values(), default=-1) + 1
            if self.max_tracked_requests and \
                    len(self._requests) > self.max_tracked_requests:
                self._prune()
        self._n_fit_labels = payload['n_fit_labels']
        self.feature_set = payload['feature_set']
        self.target_transform = payload.get('target_transform', 'symlog')
        self.seed = payload['seed']


# ---------------------------------------------------------------------------
# Label harvesting sink (report §4 rule 1: evaluation is post-mortem)
# ---------------------------------------------------------------------------

class LabelSink:
    """Sink for InfraEnv's exact travel solves -> the surrogate's label store.

    Attach via env.set_travel_label_sink(...). Exact solves from excluded
    phases (evaluation by default) are dropped: the surrogate must never
    receive labels it did not earn through training compute. A class (not a
    closure) so envs/agents holding it stay picklable for spawn workers.
    """

    def __init__(self, surrogate: SurrogateTravel,
                 exclude_phases: tuple[str, ...] = ('evaluation',)):
        self.surrogate = surrogate
        self.exclude_phases = tuple(exclude_phases)

    def __call__(self, kappa: np.ndarray, extra_veh_hours: float,
                 phase: str | None) -> None:
        if phase in self.exclude_phases:
            return
        self.surrogate.add_label(kappa, extra_veh_hours)


def make_label_sink(surrogate: SurrogateTravel,
                    exclude_phases: tuple[str, ...] = ('evaluation',)) -> LabelSink:
    return LabelSink(surrogate, exclude_phases)


class pause_tracking:
    """Context manager: pause a surrogate's demand tracking (evaluation).
    Accepts None (no-op) so callers don't need to branch."""

    def __init__(self, surrogate: SurrogateTravel | None):
        self.surrogate = surrogate

    def __enter__(self):
        if self.surrogate is not None:
            self._prev = self.surrogate.track_requests
            self.surrogate.track_requests = False
        return self

    def __exit__(self, *exc):
        if self.surrogate is not None:
            self.surrogate.track_requests = self._prev
        return False


# ---------------------------------------------------------------------------
# Demand-driven labeling + refit schedule (report §4.0 x/y rule)
# ---------------------------------------------------------------------------

class DemandLabelingSchedule:
    """The deterministic x/y demand-labeling + refit loop, called by trainers
    at episode (or round) boundaries.

    Every `every_episodes` (x) completed training episodes: solve the `top_y`
    (y) most-requested still-unlabeled configs at F3 (via the surrogate's
    attached `exact`) and add them to the store, then `maybe_refit()`. The
    z-rule (`promote_after`) lives inside SurrogateTravel itself. Keyed on the
    episode counter only — deterministic, resume-safe (counter restored from
    the trainer's episode index).
    """

    def __init__(self, surrogate: SurrogateTravel,
                 every_episodes: int = 10, top_y: int = 5):
        self.surrogate = surrogate
        self.every_episodes = max(1, int(every_episodes))
        self.top_y = int(top_y)

    def on_episode_end(self, episode_idx: int) -> bool:
        """Call with the just-completed (0-based) episode index. Returns True
        if a refit happened."""
        if (episode_idx + 1) % self.every_episodes != 0:
            return False
        return self.run_now()

    def run_now(self) -> bool:
        """Label the top-y most-requested unlabeled configs + gated refit,
        unconditionally (round-boundary variant, e.g. DCL). Returns True if a
        refit happened."""
        if self.top_y > 0 and self.surrogate._exact is not None:
            self.surrogate.label_top_requested(self.top_y)
        return self.surrogate.maybe_refit()


# ---------------------------------------------------------------------------
# Ranking-accuracy diagnostic (report §4 — the metric that matters)
# ---------------------------------------------------------------------------

def pairwise_ranking_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                              max_pairs: int = 200_000,
                              seed: int = 0) -> float:
    """Fraction of strictly-ordered true pairs whose predicted order matches.

    The decision-relevant surrogate metric (report §2.5): only ranking flips
    can change an argmin, so this — not MAPE/r² — gates the go/no-go.
    Predicted ties on a strictly-ordered true pair count as wrong. All-pairs
    when n(n-1)/2 <= max_pairs, else a seeded subsample (deterministic).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    if n < 2:
        raise ValueError("Need >= 2 values for ranking accuracy.")

    n_all = n * (n - 1) // 2
    if n_all <= max_pairs:
        iu, ju = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(seed)
        iu = rng.integers(0, n, size=max_pairs)
        ju = rng.integers(0, n, size=max_pairs)
        keep = iu != ju
        iu, ju = iu[keep], ju[keep]

    dt_true = y_true[iu] - y_true[ju]
    strict = dt_true != 0
    if not strict.any():
        raise ValueError("y_true has no strictly-ordered pairs.")
    dt_pred = y_pred[iu] - y_pred[ju]
    correct = np.sign(dt_pred[strict]) == np.sign(dt_true[strict])
    return float(np.mean(correct))
