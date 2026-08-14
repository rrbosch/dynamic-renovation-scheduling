"""Value function approximators."""
from __future__ import annotations

import numpy as np
import pickle
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from env.mdp import State

if TYPE_CHECKING:
    pass


class ValueFn(ABC):
    prefers_full_dataset: bool = False  # if True, trainer passes full buffer instead of batch_size sample
    finite_horizon: bool = True   # set by subclass __init__
    # Fit-quality diagnostics of the most recent fit ({} until fitted), merged
    # into the trainers' log_step rows so training_log.csv carries the VFA
    # accuracy over time. Subclasses set at least {'prmse', 'rank_error'}.
    last_fit_metrics: dict = {}

    # --- Per-epoch baseline (advantage target) -------------------------------
    # When enabled, the value function learns the *advantage* over a per-epoch
    # baseline b(t) = mean cost-to-go at epoch t, instead of the raw cost-to-go.
    # The dominant variance in the ADP target (mc_return - cost) is the time
    # trend (early epochs have huge remaining cost-to-go, late epochs tiny);
    # subtracting b(t) removes it so the residual the model fits is closer to the
    # act-vs-wait signal the action search must resolve. This is purely a target
    # reparameterisation: `fit_with_baseline` subtracts b(t) before fitting and
    # `predict` adds it back, so `predict` always returns a full cost-to-go
    # estimate. Q(s,a) = C(s,a) + V'(s_post) in the action generators stays a
    # valid cost estimator unchanged, for BOTH XGBoost and the neural VF.
    # b(t) is held here on the base class so every subclass inherits it.
    _baseline: np.ndarray | None = None   # shape (max_t+1,) lookup table over epoch
    _baseline_enabled: bool = False
    # (c) variant: 'epoch' (the b(t) table above) or 'heuristic_state' — a
    # FROZEN state-conditional baseline b_h(s), an XGBoost model fit once on
    # the FIRST fit_targets batch. After a heuristic warmstart that batch is
    # (almost) pure heuristic experience, so b_h(s) ≈ the heuristic policy's
    # cost-to-go and the main model learns the advantage OVER THE HEURISTIC
    # POLICY per state — a sharper reparameterisation than the epoch mean
    # (which removes only the time trend). predict adds b_h(s) back, so
    # Q(s,a) = C(s,a) + V'(s_post) stays a valid cost estimate.
    _baseline_mode: str = 'epoch'         # 'epoch' | 'heuristic_state'
    _state_baseline = None                # frozen xgboost.XGBRegressor
    # Optional feature augmenter (I4, surrogate report §2.5): callable
    # states -> (n, m) extra feature columns, appended by _feats so BOTH fit
    # and predict see them for every subclass. Must be picklable (spawn
    # workers) and deterministic.
    _feature_augmenter = None

    # Optional monotone target transform (mirrors SurrogateTravel's measured
    # win: the euro cost-to-go targets are heavy-tailed, and fitting
    # sign·log1p(y) lifted the surrogate's ranking accuracy 0.89→0.95).
    # Applied AFTER the baseline subtraction (the advantage can be negative —
    # symlog is signed), inverted inside subclass predict BEFORE the baseline
    # is added back.
    _target_transform: str = 'identity'   # 'identity' | 'symlog'

    def set_target_transform(self, mode: str) -> None:
        if mode not in ('identity', 'symlog'):
            raise ValueError(f"target transform must be 'identity' or 'symlog', got {mode!r}")
        self._target_transform = mode

    def _transform_target(self, y: np.ndarray) -> np.ndarray:
        if self._target_transform == 'symlog':
            return np.sign(y) * np.log1p(np.abs(y))
        return y

    def _inverse_target(self, p: np.ndarray) -> np.ndarray:
        if getattr(self, '_target_transform', 'identity') == 'symlog':
            return np.sign(p) * np.expm1(np.abs(p))
        return p

    def set_baseline_enabled(self, enabled: bool) -> None:
        self._baseline_enabled = bool(enabled)

    def set_baseline_mode(self, mode: str) -> None:
        if mode not in ('epoch', 'heuristic_state'):
            raise ValueError(f"baseline mode must be 'epoch' or 'heuristic_state', got {mode!r}")
        self._baseline_mode = mode
        self._baseline_enabled = True

    def set_feature_augmenter(self, augmenter) -> None:
        self._feature_augmenter = augmenter

    # Optional per-row group labels (episode ids) for the NEXT fit, set by the
    # agents before fit_targets (ADP/DQN pass Transition.episode). Consumed by
    # fits that validate with grouped splits (lasso thinning) — episodic rows
    # are dependent, and ungrouped CV leaks within-episode near-duplicates.
    _fit_groups: np.ndarray | None = None

    def set_fit_groups(self, groups: np.ndarray | None) -> None:
        self._fit_groups = None if groups is None else np.asarray(groups)

    def _fit_baseline(self, t_idx: np.ndarray, y: np.ndarray) -> None:
        """Estimate b(t) = mean(y | epoch=t) from the current training data.

        Frozen on the FIRST call (like the NN standardization stats) so the
        baseline space stays consistent across the many small fit() calls in the
        training loop. Buckets with no samples fall back to the global mean."""
        if self._baseline is not None:
            return
        t_idx = np.asarray(t_idx, dtype=np.int64)
        t_idx = np.maximum(t_idx, 0)
        max_t = int(t_idx.max())
        gmean = float(y.mean())
        b = np.full(max_t + 1, gmean, dtype=np.float64)
        sums = np.bincount(t_idx, weights=y, minlength=max_t + 1)
        cnts = np.bincount(t_idx, minlength=max_t + 1)
        nz = cnts > 0
        b[nz] = sums[nz] / cnts[nz]
        self._baseline = b

    # Optional capacity override for b_h (round-4 'weak b_h' arm: a full-capacity
    # baseline absorbs real signal and leaves a noise-like residual — cap it so
    # it removes only the coarse heuristic value trend).
    _state_baseline_params: dict | None = None

    def set_state_baseline_params(self, params: dict) -> None:
        self._state_baseline_params = dict(params)

    def _fit_state_baseline(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the frozen heuristic-state baseline b_h(s) once, on the first
        training batch (post-warmstart ⇒ heuristic experience). Seeded,
        moderate capacity — it only needs to capture the heuristic's value
        surface, not resolve action differences."""
        if self._state_baseline is not None:
            return
        import xgboost as xgb
        params = {'n_estimators': 300, 'max_depth': 8, 'learning_rate': 0.1,
                  'subsample': 0.8, 'n_jobs': -1, 'verbosity': 0,
                  'random_state': 0}
        params.update(getattr(self, '_state_baseline_params', None) or {})
        m = xgb.XGBRegressor(**params)
        m.fit(X, y)
        self._state_baseline = m

    def _baseline_for(self, states: list[State]) -> np.ndarray:
        """Baseline value per state: b(t) lookup, or b_h(s) in
        'heuristic_state' mode. Shape (len(states),)."""
        if self._baseline_mode == 'heuristic_state':
            if self._state_baseline is None:
                return np.zeros(len(states))
            return self._state_baseline.predict(self._feats(states)).astype(np.float64)
        if self._baseline is None:
            return np.zeros(len(states))
        t = np.fromiter((s.t for s in states), dtype=np.int64, count=len(states))
        t = np.clip(t, 0, len(self._baseline) - 1)
        return self._baseline[t]

    def fit_targets(self, states: list[State], y: np.ndarray) -> None:
        """Fit on (post-decision states, cost-to-go targets y).

        Wraps the subclass `fit(X, y)`. When a baseline is enabled it is frozen
        on the first call and the model is fit on the advantage y - b(·);
        `predict` adds b(·) back. When disabled, this is exactly the old
        behaviour: fit on the raw cost-to-go target."""
        # Feature-layout bookkeeping for subclasses that need the per-asset
        # block structure of _feats (monotone constraints, separable basis):
        # the flat X alone doesn't reveal N once t/augmenter columns are added.
        self._n_assets = int(states[0].d.size)
        X = self._feats(states)
        if self._baseline_enabled:
            if self._baseline_mode == 'heuristic_state':
                self._fit_state_baseline(X, y)
                y = y - self._state_baseline.predict(X).astype(np.float64)
            else:
                t_idx = np.fromiter((s.t for s in states), dtype=np.int64,
                                    count=len(states))
                self._fit_baseline(t_idx, y)
                y = y - self._baseline_for(states)
        self.fit(X, self._transform_target(np.asarray(y, dtype=np.float64)))

    def _feats(self, states: list[State]) -> np.ndarray:
        """Extract feature matrix, optionally appending t and any augmenter
        columns (surrogate congestion features — I4)."""
        X = np.concatenate([
            np.stack([s.d      for s in states]),
            np.stack([s.h      for s in states]),
            np.stack([s.ell    for s in states]),
            np.stack([s.r      for s in states]),
            np.stack([s.n_fail for s in states]),
        ], axis=1)
        if self.finite_horizon:
            t_col = np.fromiter((s.t for s in states), dtype=np.float64,
                                count=len(states)).reshape(-1, 1)
            X = np.concatenate([X, t_col], axis=1)
        # getattr: _feats is also borrowed unbound by duck-typed test doubles
        # that don't inherit the class attributes.
        augmenter = getattr(self, '_feature_augmenter', None)
        if augmenter is not None:
            X = np.concatenate([X, augmenter(states)], axis=1)
        return X

    @abstractmethod
    def predict(self, states: list[State]) -> np.ndarray:
        """Returns predicted values, shape (len(states),)."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the value function. X: (n, 5N+1) or (n, 5N), y: (n,)."""

    @abstractmethod
    def save(self, path: str) -> None: ...

    @abstractmethod
    def load(self, path: str) -> None: ...


# ---------------------------------------------------------------------------
# XGBoost value function
# ---------------------------------------------------------------------------

class XGBoostValueFn(ValueFn):
    """Wraps xgboost.XGBRegressor. Refit from scratch on each fit() call
    (default), or incrementally with `refit_mode='warm'`.

    `monotone=True` (round-5 arm): enforce cost-to-go non-decreasing in every
    d_i and n_fail_i via xgboost's native `monotone_constraints`. Domain-sound
    — worse condition / longer failure can never lower future cost — and it
    directly attacks the act-vs-wait ranking errors: a wrong sign on
    ∂V'/∂d_i is exactly an over-preserve decision. Constraints are built
    lazily on the first fit from the _feats layout ([d|h|ell|r|n_fail] blocks
    of N, then t / augmenter columns unconstrained); the symlog transform is
    monotone so it composes, and the epoch baseline b(t) is constant in d.
    (`heuristic_state` baseline would break the guarantee — rejected.)

    `refit_mode='warm'` (round-5 arm H): continue boosting onto the incumbent
    booster (`xgb_model=`) with `trees_per_refit` new rounds per fit instead
    of a 10k-tree from-scratch refit, and bound total model size by slicing
    off the OLDEST rounds first (`max_trees` cap). Dropping head trees breaks
    the additive fit transiently, but the very next boosting rounds are fit on
    the sliced model's residuals against CURRENT data, so the damage is
    repaired within the same fit() call — the published model is always
    post-repair. Net effect: each refit is a small step on a persistent,
    bounded model that gradually forgets stale targets, instead of a full
    function resample (the churn source — see §9e round-4 curve addenda).
    Early stopping is disabled in warm mode (fixed rounds ⇒ deterministic
    size bookkeeping)."""

    prefers_full_dataset: bool = True  # refits see all buffered data (both modes)

    DEFAULT_PARAMS = {
        'n_estimators': 10000,
        'max_depth': 12,
        'learning_rate': 0.2,
        'subsample': 0.8,
        'n_jobs': -1,
        'verbosity': 0,
        'early_stopping_rounds': 10,
    }

    def __init__(self, xgb_params: dict | None = None, finite_horizon: bool = True,
                 monotone: bool = False, refit_mode: str = 'scratch',
                 trees_per_refit: int = 200, max_trees: int = 2000,
                 thinning: dict | None = None):
        if refit_mode not in ('scratch', 'warm'):
            raise ValueError(f"refit_mode must be 'scratch' or 'warm', got {refit_mode!r}")
        params = {**self.DEFAULT_PARAMS, **(xgb_params or {})}
        if refit_mode == 'warm':
            params['n_estimators'] = int(trees_per_refit)
            params.pop('early_stopping_rounds', None)
        import xgboost as xgb
        self._model = xgb.XGBRegressor(**params)
        self._params = params
        self._fitted = False
        self.prmse = 0
        self.rank_error = 0.0
        self.finite_horizon = finite_horizon
        self._monotone = bool(monotone)
        self._refit_mode = refit_mode
        self._trees_per_refit = int(trees_per_refit)
        self._max_trees = int(max_trees)
        # Lasso ensemble thinning (round-5; agent.extra.vf_thinning — see
        # _maybe_thin for semantics and the lasso_thinning library docs).
        self._thinning = dict(thinning) if thinning else None
        self._thinned_model = None      # compiled pruned booster serving predict
        self._thin_metrics: dict = {}

    def set_monotone(self, enabled: bool) -> None:
        self._monotone = bool(enabled)

    def _monotone_constraints(self, n_features: int) -> tuple:
        """(+1 on the d and n_fail blocks, 0 elsewhere.) Needs _n_assets,
        recorded by fit_targets before _feats is built."""
        n = getattr(self, '_n_assets', None)
        if n is None:
            raise RuntimeError(
                "monotone=True requires fitting via fit_targets(states, y) so the "
                "per-asset feature layout is known (got a bare fit(X, y) call).")
        c = np.zeros(n_features, dtype=int)
        c[0:n] = 1              # d block
        c[4 * n:5 * n] = 1      # n_fail block
        return tuple(int(v) for v in c)

    def predict(self, states: list[State], X: np.ndarray | None = None) -> np.ndarray:
        """X: optional pre-built feature matrix (DecomposedValueFn shares one
        _feats call across both heads — the augmenter can be expensive).

        With thinning active, predictions are served by the COMPILED pruned
        booster (typically ~10-60 trees vs a 300-10k pool) — the action-search
        hot path gets native small-ensemble speed. Falls back to the full pool
        when the last thin failed its no-loss certificate (on_failure='full')."""
        if not self._fitted:
            return np.zeros(len(states))
        if X is None:
            X = self._feats(states)
        model = self._thinned_model if self._thinned_model is not None else self._model
        preds = self._inverse_target(model.predict(X).astype(np.float64))
        if self._baseline_enabled:
            # Model learned the advantage y - b(t); add b(t) back so predict
            # returns a full cost-to-go estimate (Q reconstruction unchanged).
            preds = preds + self._baseline_for(states)
        preds[preds < 0.01] = 0.01
        return preds

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator = None) -> None:
        import xgboost as xgb
        if rng is None:
            rng = np.random.default_rng(42)
        params = dict(self._params)
        if self._monotone:
            params['monotone_constraints'] = self._monotone_constraints(X.shape[1])
        # 10% validation split (early stopping in scratch mode; metrics only in warm)
        n_val = max(1, int(0.1 * len(X)))
        idx = rng.permutation(len(X))
        X_train, y_train = X[idx[n_val:]], y[idx[n_val:]]
        X_val, y_val = X[idx[:n_val]], y[idx[:n_val]]

        if self._refit_mode == 'warm' and self._fitted:
            # Continue boosting onto the incumbent. Forget oldest rounds first
            # so total size stays <= max_trees AFTER adding this refit's trees;
            # the new rounds are then fit on the sliced model's residuals, so
            # the head-drop is repaired before the model is published.
            prev = self._model.get_booster()
            total = prev.num_boosted_rounds()
            overflow = total + self._trees_per_refit - self._max_trees
            if overflow > 0:
                prev = prev[overflow:]
            self._model = xgb.XGBRegressor(**params)
            self._model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                            verbose=False, xgb_model=prev)
        else:
            self._model = xgb.XGBRegressor(**params)
            self._model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        self._fitted = True
        self._maybe_thin(X, y)
        if getattr(self._model, 'best_score', None) is not None:
            self.prmse = self._model.best_score / y.mean()
        else:  # warm mode: no early stopping — compute the val RMSE directly
            v_pred = self._model.predict(X_val)
            self.prmse = float(np.sqrt(np.mean((v_pred - y_val) ** 2))) / (abs(float(y.mean())) + 1e-12)
        y_pred = self._model.predict(X)
        n = len(y)
        true_ranks = np.argsort(np.argsort(y))
        pred_ranks = np.argsort(np.argsort(y_pred))
        self.rank_error = float(np.mean(np.abs(true_ranks - pred_ranks) / n))
        self.last_fit_metrics = {'prmse': float(self.prmse),
                                 'rank_error': self.rank_error,
                                 **self._thin_metrics}
        print(f"proportional RMSE: {self.prmse:.4f}  |  rank error: {self.rank_error:.4f}")

    def _maybe_thin(self, X: np.ndarray, y: np.ndarray) -> None:
        """Lasso-thin the freshly fitted pool and compile the deployed model.

        Uses the local `lasso_thinning` library (Bosch 2026, sibling project
        `Lasso_ensemble_thinning/`): exact non-negative LARS path on the
        per-tree prediction matrix, candidate supports scored by unpenalized
        OLS refits under grouped CV, smallest support whose validation loss
        is <= full-pool baseline × (1 + tolerance). The winner recipe from its
        RL case study (built on THIS project's episodes): gentle boosting
        continuation (pair with refit_mode='warm') + episode-GROUPED
        validation + tolerance 0 — grouping and boosting only pay off
        together, and `min_trees` beats `best_loss` everywhere on episodic
        data (selection-level winner's curse).

        Deployment: on `constraint_met`, predict() is served by the compiled
        standalone pruned booster (`to_model()`, JSON model surgery — native
        small-ensemble speed in the action-search hot path). On failure the
        full pool serves (the library's `on_failure='full'` semantics). The
        POOL always remains `self._model` — warm continuations boost on
        full-pool residuals, matching the library's no-loss baseline.

        Composition: runs on the transformed/baselined target space the model
        was fit in (thinning re-weights margins; the predict pipeline inverts
        transform/baseline afterwards as usual). With monotone=True the
        certificate-preserving weights are non-negative (positive=True), so a
        conic combination of monotone trees stays monotone.

        References: Friedman & Popescu (2003), "Importance Sampled Learning
        Ensembles" (post-hoc lasso re-weighting of tree ensembles); Efron,
        Hastie, Johnstone & Tibshirani (2004), "Least Angle Regression",
        Ann. Statist. 32(2); Meinshausen (2007), "Relaxed Lasso", CSDA 52(1).
        """
        if not self._thinning:
            return
        from lasso_thinning import thin_ensemble
        cfg = self._thinning
        grouped = bool(cfg.get('grouped', True))
        max_rows = int(cfg.get('max_rows', 20000))
        groups = getattr(self, '_fit_groups', None)
        if groups is not None and len(groups) != len(X):
            groups = None                       # stale labels from another fit path

        # Subsample the thinning set (the per-tree matrix is (rows × trees) —
        # 200k×2000 would be GBs). Whole episodes when grouped, else uniform.
        rng = np.random.default_rng(0)
        if len(X) > max_rows:
            if grouped and groups is not None:
                keep, count = [], 0
                for g in rng.permutation(np.unique(groups)):
                    keep.append(g)
                    count += int((groups == g).sum())
                    if count >= max_rows:
                        break
                mask = np.isin(groups, keep)
            else:
                mask = np.zeros(len(X), dtype=bool)
                mask[rng.choice(len(X), max_rows, replace=False)] = True
            Xs, ys = X[mask], y[mask]
            gs = groups[mask] if groups is not None else None
        else:
            Xs, ys, gs = X, y, groups

        # Grouped validation needs enough distinct episodes; rows from old
        # pickled buffers all carry -1 → fall back to ungrouped CV.
        use_groups = None
        if grouped and gs is not None and len(np.unique(gs)) >= 5:
            use_groups = gs
        thinned = thin_ensemble(
            self._model, Xs, ys,
            tolerance=float(cfg.get('tolerance', 0.0)),
            val_split=cfg.get('val_split', 'cv'),
            selection=cfg.get('selection', 'lars'),
            groups=use_groups,
        )
        if thinned.constraint_met:
            self._thinned_model = thinned.to_model()
            # Early-stopped pools stamp best_iteration on the booster; the
            # surgery carries it over, and sklearn predict would then slice
            # iteration_range past the pruned model's tree count. Strip it —
            # the pruned model's trees are exactly the deployment set.
            _b = self._thinned_model.get_booster()
            if _b.attr('best_iteration') is not None:
                _b.set_attr(best_iteration=None, best_score=None)
            deployed = int(thinned.n_trees)
        else:                                   # on_failure='full': serve the pool
            self._thinned_model = None
            deployed = int(self._model.get_booster().num_boosted_rounds())
        self._thin_metrics = {
            'thin_kept': int(thinned.n_trees),
            'thin_pool': int(thinned.n_trees_original),
            'thin_constraint_met': int(thinned.constraint_met),
            'thin_deployed_trees': deployed,
            'thin_grouped': int(use_groups is not None),
        }
        print(f"[thin] {thinned.n_trees}/{thinned.n_trees_original} trees kept, "
              f"constraint {'met' if thinned.constraint_met else 'NOT met -> full pool'}"
              f" ({'grouped' if use_groups is not None else 'ungrouped'} cv)")

    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump({'model': self._model, 'fitted': self._fitted,
                         'baseline': self._baseline,
                         'baseline_enabled': self._baseline_enabled,
                         'baseline_mode': self._baseline_mode,
                         'state_baseline': self._state_baseline,
                         'target_transform': self._target_transform,
                         'thinned_model': self._thinned_model,
                         'thin_metrics': self._thin_metrics}, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._model = data['model']
        self._fitted = data['fitted']
        self._baseline = data.get('baseline')
        self._baseline_enabled = data.get('baseline_enabled', False)
        self._baseline_mode = data.get('baseline_mode', 'epoch')
        self._state_baseline = data.get('state_baseline')
        self._target_transform = data.get('target_transform', 'identity')
        self._thinned_model = data.get('thinned_model')
        self._thin_metrics = data.get('thin_metrics', {})


# ---------------------------------------------------------------------------
# Decomposed value function (two heads: maint+risk / travel)
# ---------------------------------------------------------------------------

class DecomposedValueFn(ValueFn):
    """Two-head decomposed value function: V'(s) = V'_mr(s) + V'_tv(s).

    The travel head fits the travel component of the future return (the hard,
    network-coupled congestion surface); the maint+risk head fits the remainder
    (smooth, near per-asset-additive). A single monolithic V' must express the
    sum of two structurally different surfaces with one tree ensemble; separate
    heads let each fit its own scale and shape, and the per-head fit metrics
    (mr_*/tv_* in training_log.csv) show WHICH part the VFA fails on.

    Wiring: the trainer's backward pass assigns `mc_return_travel` alongside
    `mc_return` (n-step bootstraps each head off its own predictions);
    ADPAgent.update routes component targets here via `fit_components`.
    `predict` returns the sum, so Q(s,a) = C(s,a) + V'(s_post) in the action
    generators is unchanged. XGBoost heads only (the campaign's ADP baseline);
    baseline ('epoch' only) / symlog transform / feature augmenter apply
    per head."""

    prefers_full_dataset: bool = True
    is_decomposed: bool = True

    def __init__(self, xgb_params: dict | None = None, finite_horizon: bool = True):
        self.mr = XGBoostValueFn(xgb_params, finite_horizon=finite_horizon)
        self.tv = XGBoostValueFn(xgb_params, finite_horizon=finite_horizon)
        self.finite_horizon = finite_horizon

    # --- configuration: delegated to both heads ---------------------------
    def set_baseline_enabled(self, enabled: bool) -> None:
        self.mr.set_baseline_enabled(enabled)
        self.tv.set_baseline_enabled(enabled)

    def set_baseline_mode(self, mode: str) -> None:
        if mode == 'heuristic_state':
            raise ValueError(
                "advantage_baseline='heuristic_state' is not supported with "
                "value_fn='decomposed': the trainer's b_h pre-pass fits TOTAL "
                "returns, which has no per-head split. Use the epoch baseline.")
        self.mr.set_baseline_mode(mode)
        self.tv.set_baseline_mode(mode)

    def set_target_transform(self, mode: str) -> None:
        self.mr.set_target_transform(mode)
        self.tv.set_target_transform(mode)

    def set_feature_augmenter(self, augmenter) -> None:
        self.mr.set_feature_augmenter(augmenter)
        self.tv.set_feature_augmenter(augmenter)

    def _feats(self, states: list[State]) -> np.ndarray:
        return self.mr._feats(states)

    # --- predict / fit ----------------------------------------------------
    def predict_components(self, states: list[State]) -> tuple[np.ndarray, np.ndarray]:
        """(V'_mr, V'_tv) — the feature matrix is built once and shared."""
        X = self.mr._feats(states)
        return self.mr.predict(states, X=X), self.tv.predict(states, X=X)

    def predict(self, states: list[State]) -> np.ndarray:
        v_mr, v_tv = self.predict_components(states)
        return v_mr + v_tv

    def fit_components(self, states: list[State], y_mr: np.ndarray,
                       y_tv: np.ndarray) -> None:
        """Fit each head on its component target (baseline/transform per head)."""
        self.mr.fit_targets(states, np.asarray(y_mr, dtype=np.float64))
        self.tv.fit_targets(states, np.asarray(y_tv, dtype=np.float64))
        self.last_fit_metrics = {
            **{f'mr_{k}': v for k, v in self.mr.last_fit_metrics.items()},
            **{f'tv_{k}': v for k, v in self.tv.last_fit_metrics.items()},
        }

    def fit_targets(self, states: list[State], y: np.ndarray) -> None:
        raise RuntimeError(
            "DecomposedValueFn is fit via fit_components(states, y_mr, y_tv); a "
            "total-target fit_targets call indicates a wiring bug (ADPAgent.update "
            "routes on is_decomposed; other agents don't support 'decomposed').")

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise RuntimeError("DecomposedValueFn has no single-model fit; "
                           "use fit_components.")

    def save(self, path: str) -> None:
        self.mr.save(path + '.mr')
        self.tv.save(path + '.tv')

    def load(self, path: str) -> None:
        self.mr.load(path + '.mr')
        self.tv.load(path + '.tv')


# ---------------------------------------------------------------------------
# Neural value function (stub)
# ---------------------------------------------------------------------------

class NeuralValueFn(ValueFn):
    """MLP in torch. Input dim = 5N (or 5N+1 with finite_horizon=True), output dim = 1."""

    def __init__(self, hidden_dims: list[int] = (256, 256), lr: float = 1e-3,
                 finite_horizon: bool = True):
        self.hidden_dims = list(hidden_dims)
        self.lr = lr
        self._model = None
        self._optimizer = None
        self._input_dim: int | None = None
        self.finite_horizon = finite_horizon
        # Standardization stats. The targets here are euro cost-to-go values of
        # magnitude ~1e9-1e11 and the input columns span very different scales
        # (d in [0,1], n_fail / t up to T). A plain-MSE MLP with grad clipping
        # cannot fit raw targets of that magnitude (loss ~1e22, clipped grads
        # never move the net -> predictions collapse to a near-constant, which
        # makes the action generator unable to rank candidates -> do-nothing
        # policy). Tree models (XGBoost) are scale-invariant and so do not need
        # this. We z-score inputs and targets at fit time and invert on predict.
        # Stats are frozen on the FIRST fit() call so the persistent network
        # (reused across the many small fit() calls in the training loop) always
        # sees a consistent input scaling and target space.
        self._x_mean = None
        self._x_std = None
        self._y_mean: float | None = None
        self._y_std: float | None = None
        self._stats_frozen: bool = False

    def _freeze_stats(self, X: np.ndarray, y: np.ndarray) -> None:
        self._x_mean = X.mean(axis=0)
        x_std = X.std(axis=0)
        x_std[x_std < 1e-8] = 1.0  # guard constant columns (e.g. h all-zero early)
        self._x_std = x_std
        self._y_mean = float(y.mean())
        y_std = float(y.std())
        self._y_std = y_std if y_std > 1e-8 else 1.0
        self._stats_frozen = True

    def _build(self, input_dim: int) -> None:
        import torch
        import torch.nn as nn

        layers = []
        in_dim = input_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self._model = nn.Sequential(*layers).float()
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        self._input_dim = input_dim

    def predict(self, states: list[State]) -> np.ndarray:
        import torch
        if self._model is None:
            return np.zeros(len(states))
        X = self._feats(states)
        if self._stats_frozen:
            X = (X - self._x_mean) / self._x_std
        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            preds = self._model(X_t).squeeze(-1).numpy()
        if self._stats_frozen:
            preds = preds * self._y_std + self._y_mean
        preds = self._inverse_target(np.asarray(preds, dtype=np.float64))
        if self._baseline_enabled:
            # Model learned the advantage y - b(t); add b(t) back so predict
            # returns a full cost-to-go estimate (Q reconstruction unchanged).
            preds = preds + self._baseline_for(states)
        # Cost-to-go is non-negative; clamp like XGBoostValueFn to avoid the
        # action generator being misled by spurious negative values.
        preds = np.maximum(preds, 0.01)
        return preds

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        import torch
        import torch.nn.functional as F

        if self._model is None:
            self._build(X.shape[1])

        # Freeze input/target standardization stats on the first fit, then reuse
        # them for the lifetime of this (persistent) network. See __init__ note.
        if not self._stats_frozen:
            self._freeze_stats(X, y)

        Xn = (X - self._x_mean) / self._x_std
        yn = (y - self._y_mean) / self._y_std

        X_t = torch.tensor(Xn, dtype=torch.float32)
        y_t = torch.tensor(yn, dtype=torch.float32)

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)

        self._model.train()
        for epoch in range(50):
            for xb, yb in loader:
                self._optimizer.zero_grad()
                pred = self._model(xb).squeeze(-1)
                loss = F.mse_loss(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                self._optimizer.step()

        # Fit-quality diagnostics (in-sample; mirrors XGBoostValueFn's print):
        # proportional RMSE in raw target units + normalized rank error.
        self._model.eval()
        with torch.no_grad():
            y_pred = (self._model(X_t).squeeze(-1).numpy() * self._y_std + self._y_mean)
        rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
        prmse = rmse / (abs(float(y.mean())) + 1e-12)
        n = len(y)
        true_ranks = np.argsort(np.argsort(y))
        pred_ranks = np.argsort(np.argsort(y_pred))
        rank_error = float(np.mean(np.abs(true_ranks - pred_ranks) / n))
        self.last_fit_metrics = {'prmse': prmse, 'rank_error': rank_error}
        print(f"proportional RMSE: {prmse:.4f}  |  rank error: {rank_error:.4f} (neural, in-sample)")

    def save(self, path: str) -> None:
        import torch
        torch.save({
            'state_dict': self._model.state_dict() if self._model else None,
            'optimizer_state_dict': self._optimizer.state_dict() if self._optimizer else None,
            'hidden_dims': self.hidden_dims,
            'lr': self.lr,
            'input_dim': self._input_dim,
            'stats_frozen': self._stats_frozen,
            'x_mean': self._x_mean,
            'x_std': self._x_std,
            'y_mean': self._y_mean,
            'y_std': self._y_std,
            'baseline': self._baseline,
            'baseline_enabled': self._baseline_enabled,
            'target_transform': self._target_transform,
        }, path)

    def load(self, path: str) -> None:
        import torch
        # weights_only=False: checkpoint stores numpy standardization stats
        # (x_mean/x_std/...) alongside tensors. These are locally produced,
        # trusted files; torch>=2.6 defaults weights_only=True which rejects them.
        data = torch.load(path, weights_only=False)
        self.hidden_dims = data['hidden_dims']
        self.lr = data['lr']
        self._stats_frozen = data.get('stats_frozen', False)
        self._x_mean = data.get('x_mean')
        self._x_std = data.get('x_std')
        self._y_mean = data.get('y_mean')
        self._y_std = data.get('y_std')
        self._baseline = data.get('baseline')
        self._baseline_enabled = data.get('baseline_enabled', False)
        self._target_transform = data.get('target_transform', 'identity')
        if data['state_dict'] is not None:
            self._build(data['input_dim'])
            self._model.load_state_dict(data['state_dict'])
            if data.get('optimizer_state_dict') is not None and self._optimizer is not None:
                self._optimizer.load_state_dict(data['optimizer_state_dict'])


# ---------------------------------------------------------------------------
# Separable (per-asset additive) value function
# ---------------------------------------------------------------------------

class SeparableValueFn(ValueFn):
    """Classic separable ADP approximation: V'(s) = Σ_i v_i(x_i) + g(coupling).

    Each asset contributes an additive term v_i over a fixed per-asset basis
    (binned condition, renovation state, restriction/repair flags, failure
    counter — per-asset coefficients, so heterogeneous lengths/costs are
    absorbed), plus a small global coupling term g over concurrency features
    (how many assets are simultaneously closed/restricted/failed — the only
    place network interaction enters). Fit by ridge regression on the joint
    return: closed-form, deterministic, milliseconds per refit — the opposite
    end of the capacity spectrum from the 10k-tree XGBoost V', and monotone
    trends are readable directly off the coefficients (interpretability for
    the paper).

    Rationale (round-5 arm I): every flexible V' tried so far oscillates or
    over-preserves travel; a low-variance structured approximation tests
    whether the ADP failure is estimation variance (separable should be
    stable) or genuinely missing coupling structure (separable should
    plateau at a poor level — its additive form cannot express congestion
    synergy beyond the global concurrency count).

    References
    ----------
    - Powell, W.B. (2011). "Approximate Dynamic Programming: Solving the
      Curses of Dimensionality", 2nd ed., Wiley. Ch. 8: separable additive
      value function approximations.
    - Godfrey, G.A., Powell, W.B. (2002). "An Adaptive Dynamic Programming
      Algorithm for Dynamic Fleet Management." Transportation Science 36(1).
      Separable (per-resource) concave VFAs fit by stochastic updates.
    """

    prefers_full_dataset: bool = True   # ridge refit is cheap; use all data
    N_D_BINS = 10
    NF_MAX = 6                          # n_fail one-hot clipped to 0..NF_MAX

    def __init__(self, finite_horizon: bool = True, alpha: float = 1e-3,
                 T_norm: float = 200.0):
        self.finite_horizon = finite_horizon
        self.alpha = float(alpha)
        self.T_norm = float(T_norm)     # t scale for the coupling features
        self._w: np.ndarray | None = None
        self._n_assets: int | None = None

    # ---- basis -----------------------------------------------------------
    def _basis_dim_per_asset(self) -> int:
        return self.N_D_BINS + 2 + 1 + 1 + (self.NF_MAX + 1)  # d bins, h(2), ell, r, nf

    def _feats(self, states: list[State]) -> np.ndarray:
        """Per-asset additive basis + global coupling features (overrides the
        flat 5N layout — fit_targets/baselines all build on this basis)."""
        n_states = len(states)
        N = states[0].d.size
        P = self._basis_dim_per_asset()
        d = np.stack([s.d for s in states])            # (n, N)
        h = np.stack([s.h for s in states])
        ell = np.stack([s.ell for s in states])
        r = np.stack([s.r for s in states])
        nf = np.stack([s.n_fail for s in states])

        X = np.zeros((n_states, N * P), dtype=np.float64)
        d_bin = np.minimum((d * self.N_D_BINS).astype(int), self.N_D_BINS - 1)
        nf_bin = np.minimum(nf.astype(int), self.NF_MAX)
        cols = np.arange(N) * P
        rows = np.arange(n_states)[:, None]
        X[rows, cols + d_bin] = 1.0                              # d one-hot
        X[rows, cols + self.N_D_BINS] = h                        # h linear
        X[rows, cols + self.N_D_BINS + 1] = (h > 0)              # under renovation
        X[rows, cols + self.N_D_BINS + 2] = ell
        X[rows, cols + self.N_D_BINS + 3] = r
        X[rows, cols + self.N_D_BINS + 4 + nf_bin] = 1.0         # n_fail one-hot

        closed = (h > 0).sum(axis=1) / N                         # coupling terms
        failed = ((nf > 0) & (h <= 0)).sum(axis=1) / N
        restr = ell.sum(axis=1) / N
        coup = [closed, closed ** 2, restr, failed, np.ones(n_states)]
        if self.finite_horizon:
            t = np.fromiter((s.t for s in states), dtype=np.float64,
                            count=n_states) / self.T_norm
            coup += [t, t ** 2]
        X = np.concatenate([X, np.stack(coup, axis=1)], axis=1)
        augmenter = getattr(self, '_feature_augmenter', None)
        if augmenter is not None:
            X = np.concatenate([X, augmenter(states)], axis=1)
        return X

    # ---- fit / predict ---------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n, p = X.shape
        A = X.T @ X + self.alpha * n * np.eye(p)
        self._w = np.linalg.solve(A, X.T @ y)
        y_pred = X @ self._w
        rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
        self.prmse = rmse / (abs(float(y.mean())) + 1e-12)
        true_ranks = np.argsort(np.argsort(y))
        pred_ranks = np.argsort(np.argsort(y_pred))
        self.rank_error = float(np.mean(np.abs(true_ranks - pred_ranks) / n))
        self.last_fit_metrics = {'prmse': float(self.prmse),
                                 'rank_error': self.rank_error}
        print(f"proportional RMSE: {self.prmse:.4f}  |  rank error: "
              f"{self.rank_error:.4f} (separable ridge)")

    def predict(self, states: list[State]) -> np.ndarray:
        if self._w is None:
            return np.zeros(len(states))
        preds = self._inverse_target((self._feats(states) @ self._w).astype(np.float64))
        if self._baseline_enabled:
            preds = preds + self._baseline_for(states)
        preds[preds < 0.01] = 0.01
        return preds

    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump({'w': self._w, 'alpha': self.alpha, 'T_norm': self.T_norm,
                         'baseline': self._baseline,
                         'baseline_enabled': self._baseline_enabled,
                         'target_transform': self._target_transform}, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._w = data['w']
        self.alpha = data.get('alpha', 1e-3)
        self.T_norm = data.get('T_norm', 200.0)
        self._baseline = data.get('baseline')
        self._baseline_enabled = data.get('baseline_enabled', False)
        self._target_transform = data.get('target_transform', 'identity')
