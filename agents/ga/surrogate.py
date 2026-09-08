"""Closure-pattern travel surrogate: the PLBE paper's XGBoost quantile regressor.

The estimator for the travel cost g(kappa) of patterns that are not yet in the
exact cache. Faithful to the paper's dominant configuration (Bosch, Rogetzer,
van Heeswijk & Mes, arXiv:2602.15554): ``reg:quantileerror`` (pinball loss) at
a low quantile — 0.2 — so that predictions tend to *under*-estimate the true
cost and the resulting fitness bound is optimistic; a 10 % holdout with early
stopping; refit on the whole exact cache every +1000 exact solves (paced by
solves, not cache size). Predictions are clamped from below at the all-nominal
baseline (0 here: g is the extra travel over the no-closure network).

Features: the ternary pattern one-hot encoded as 2N columns
``[restricted_i ... , renovating_i ...]`` — the paper's sparse per-scenario
indicator, extended to the two closure severities of this MDP.
"""
from __future__ import annotations

import numpy as np


class PatternQuantileSurrogate:
    """XGBoost pinball-loss regressor on closure patterns (lazy xgboost import)."""

    def __init__(self, n_assets: int, quantile: float = 0.2,
                 min_train: int = 200, retrain_interval: int = 1000,
                 n_estimators: int = 1000, max_depth: int = 8,
                 learning_rate: float = 0.1, reg_lambda: float = 0.1,
                 early_stopping_rounds: int = 10, seed: int = 0):
        self.n_assets = int(n_assets)
        self.quantile = float(quantile)
        self.min_train = int(min_train)
        self.retrain_interval = int(retrain_interval)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.seed = int(seed)
        self._model = None
        self.n_fits = 0
        self.last_fit_solves = -1        # cache.n_solves at the last fit
        self.log: list[dict] = []        # per-fit diagnostics (surrogate.csv analog)

    @property
    def trained(self) -> bool:
        return self._model is not None

    @staticmethod
    def features(rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.uint8)
        if rows.ndim == 1:
            rows = rows[None, :]
        return np.concatenate([(rows == 1), (rows == 2)], axis=1).astype(np.float32)

    def fit(self, rows: np.ndarray, values: np.ndarray) -> bool:
        """Fit on all cached (pattern, exact cost) pairs; False if too few."""
        y = np.asarray(values, dtype=float)
        n = len(y)
        if n < max(self.min_train, 2):
            return False
        import xgboost as xgb   # heavy import, only when actually fitting

        X = self.features(rows)
        rng = np.random.default_rng(self.seed + self.n_fits)
        perm = rng.permutation(n)
        n_val = int(0.1 * n)
        use_val = n_val >= 5
        params = dict(objective='reg:quantileerror', quantile_alpha=self.quantile,
                      n_estimators=self.n_estimators, max_depth=self.max_depth,
                      learning_rate=self.learning_rate, reg_lambda=self.reg_lambda,
                      tree_method='hist', grow_policy='lossguide',
                      random_state=self.seed, n_jobs=1, verbosity=0)
        if use_val:
            params['early_stopping_rounds'] = self.early_stopping_rounds
            val, tr = perm[:n_val], perm[n_val:]
        else:
            val, tr = None, perm
        model = xgb.XGBRegressor(**params)
        if use_val:
            model.fit(X[tr], y[tr], eval_set=[(X[val], y[val])], verbose=False)
        else:
            model.fit(X[tr], y[tr], verbose=False)
        self._model = model
        self.n_fits += 1
        entry = {'n_train': int(len(tr)), 'n_val': int(n_val if use_val else 0),
                 'quantile': self.quantile}
        if use_val:
            p = np.maximum(model.predict(X[val]).astype(float), 0.0)
            d = y[val] - p
            q = self.quantile
            entry['pinball'] = float(np.mean(np.maximum(q * d, (q - 1.0) * d)))
            entry['coverage'] = float(np.mean(y[val] >= p))     # ideal ≈ 1 - q
            entry['mape'] = float(np.mean(np.abs(d) / np.maximum(np.abs(y[val]), 1.0)))
        self.log.append(entry)
        return True

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """Optimistic estimates for patterns (clamped at the 0 baseline)."""
        if self._model is None:
            raise RuntimeError("surrogate not trained")
        p = self._model.predict(self.features(rows)).astype(float)
        return np.maximum(p, 0.0)
