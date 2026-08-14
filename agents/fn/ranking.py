"""Ranking-based value function using XGBoost LambdaRank."""
from __future__ import annotations

import numpy as np
import pickle

from agents.fn.value_fn import ValueFn
from env.mdp import State


class RankingValueFn(ValueFn):
    """
    XGBoost LambdaRank value function.
    Lower scores = better cost-to-go (lower is better convention).
    Drop-in replacement for XGBoostValueFn in DQNAgent.
    """

    prefers_full_dataset: bool = True

    DEFAULT_PARAMS = {
        'n_estimators': 500,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'objective': 'rank:pairwise',
        'n_jobs': -1,
        'verbosity': 0,
    }

    def __init__(self, xgb_params: dict | None = None, finite_horizon: bool = True,
                 calibrate: bool = True):
        self._params = {**self.DEFAULT_PARAMS, **(xgb_params or {})}
        import xgboost as xgb
        self._model = xgb.XGBRanker(**self._params)
        self._fitted = False
        self.finite_horizon = finite_horizon
        self.last_rank_errors: np.ndarray | None = None
        # calibrate=True (default): predictions are isotonic-mapped back to the
        # euro cost-to-go scale (see fit) so Q = C + V' stays scale-consistent.
        # False restores the legacy raw-score behaviour.
        self.calibrate = calibrate
        self._calibrator = None

    def predict(self, states: list[State]) -> np.ndarray:
        """Cost-to-go estimates: isotonic-calibrated euros when calibrate=True
        (ranking identical to the raw LambdaRank scores), else raw scores.

        The calibrator maps score -> the y that `fit` saw, which (via
        fit_targets) is the baseline-subtracted, transformed target — so invert
        the transform and add the baseline back here, mirroring
        XGBoostValueFn.predict, to return a full euro cost-to-go."""
        if not self._fitted:
            return np.zeros(len(states))
        X = self._feats(states)
        scores = self._model.predict(X)
        if self._calibrator is not None:
            preds = self._inverse_target(
                self._calibrator.predict(scores).astype(np.float64))
            if self._baseline_enabled:
                preds = preds + self._baseline_for(states)
            return preds
        return scores

    def set_baseline_enabled(self, enabled: bool) -> None:
        if enabled and not self.calibrate:
            raise ValueError("advantage_baseline requires calibrate=True on "
                             "RankingValueFn (raw scores have no euro scale to "
                             "add the baseline back onto)")
        super().set_baseline_enabled(enabled)

    def set_target_transform(self, mode: str) -> None:
        if mode != 'identity' and not self.calibrate:
            raise ValueError("value_target_transform requires calibrate=True on "
                             "RankingValueFn (raw scores are never inverted)")
        super().set_target_transform(mode)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit with pairwise ranking objective.
        Constructs a single query group from all samples.
        y values are treated as relevance labels (higher = worse, so we negate).
        """
        import xgboost as xgb

        # For LambdaRank: higher relevance = preferred. Since lower cost-to-go = better,
        # we negate y so that samples with lower y get higher relevance.
        y_rel = -y

        # Normalize to non-negative integers for ranking
        y_min = y_rel.min()
        y_rel_shifted = y_rel - y_min

        # Single group: all samples in one query
        group = np.array([len(X)], dtype=int)

        self._model = xgb.XGBRanker(**self._params)
        self._model.fit(X, y_rel_shifted, group=group)
        self._fitted = True

        # Compute rank displacement as a meaningful pred_error proxy in [0, 1].
        pred = self._model.predict(X)
        n = len(y)
        true_ranks = np.argsort(np.argsort(y))
        pred_ranks = np.argsort(np.argsort(pred))
        self.last_rank_errors = np.abs(true_ranks - pred_ranks) / n
        self.last_fit_metrics = {'rank_error': float(np.mean(self.last_rank_errors))}

        # Monotone calibration back to COST scale (required for ADP's
        # Q = C(s,a) + V'(s_post): raw LambdaRank scores are unit-less ~O(10),
        # so added to euro-scale immediate costs they would vanish and the
        # argmin would collapse to myopic greedy). Isotonic regression of the
        # cost-to-go target on the (negated) score preserves the learned
        # ranking EXACTLY while restoring euro units. Deterministic.
        if self.calibrate:
            from sklearn.isotonic import IsotonicRegression
            self._calibrator = IsotonicRegression(increasing='auto', out_of_bounds='clip')
            # lower score = better (lower cost-to-go) → increasing in -pred? The
            # ranker was fit with relevance = -y, so HIGH score = LOW cost:
            # cost is a DECREASING function of the score.
            self._calibrator.fit(pred, y, sample_weight=None)

    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump({'model': self._model, 'fitted': self._fitted,
                         'calibrator': self._calibrator,
                         'baseline': self._baseline,
                         'baseline_enabled': self._baseline_enabled,
                         'baseline_mode': self._baseline_mode,
                         'state_baseline': self._state_baseline,
                         'target_transform': self._target_transform}, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._model = data['model']
        self._fitted = data['fitted']
        self._calibrator = data.get('calibrator')
        self._baseline = data.get('baseline')
        self._baseline_enabled = data.get('baseline_enabled', False)
        self._baseline_mode = data.get('baseline_mode', 'epoch')
        self._state_baseline = data.get('state_baseline')
        self._target_transform = data.get('target_transform', 'identity')
