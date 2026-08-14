"""Value-based agents: ADPAgent (post-decision) and DQNAgent (next-state TD)."""
from __future__ import annotations

import abc
import copy
import numpy as np

from agents.base import Agent
from agents.fn.value_fn import ValueFn
from agents.action_gen import ActionGenerator
from env.mdp import State, InfraEnv
from training.buffer import Transition


class ValueBasedAgent(Agent, abc.ABC):
    """Abstract base for value-function agents with a shared action generator."""

    def __init__(
        self,
        value_fn: ValueFn,
        action_gen: ActionGenerator,
        env: InfraEnv,
        training_config,  # TrainingConfig — imported lazily to avoid circular
        finite_horizon: bool = True,
        init_action_mode: str = 'empty',
        warmstart_policy: 'Agent | None' = None,
        n_step: int = 0,
    ):
        self.value_fn = value_fn
        self.action_gen = action_gen
        self.env = env
        self.training_config = training_config
        self.finite_horizon = finite_horizon
        # n-step ADP target: 0 ⇒ full-horizon MC return (default). >0 ⇒ the trainer's
        # backward pass uses an n-step return bootstrapped off V' (see
        # training.trainer._assign_mc_returns). ADP-only; ignored by DQN (uses TD target).
        self.n_step = int(n_step)
        # Action-search seed: 'empty' starts from do-nothing; 'policy' starts the
        # search from `warmstart_policy`'s action at each decision (set externally
        # in build_experiment — same heuristic used to warmstart the buffer).
        self.init_action_mode = init_action_mode
        self.warmstart_policy = warmstart_policy
        # Surrogate-in-search (report §3.1 I1; set externally in build_experiment):
        # when a TravelCostModel is attached, the action search evaluates every
        # candidate's c_travel with it (batched) instead of exact TAP. env.step
        # stays exact (exact-commit) — training targets are never contaminated.
        self.search_travel_model = None

    def act(self, state: State) -> np.ndarray:
        init_action = None
        if self.init_action_mode == 'policy' and self.warmstart_policy is not None:
            init_action = self.warmstart_policy.act(state)
        action = self.action_gen.generate(state, self.value_fn, self.env,
                                          init_action=init_action,
                                          travel_model=self.search_travel_model)
        self.step_metrics = dict(getattr(self.action_gen, 'last_metrics', {}))
        return action

    @abc.abstractmethod
    def update(self, transitions: list[Transition]) -> None: ...

    def save(self, path: str) -> None:
        """Save value function to `path/`."""
        import os
        os.makedirs(path, exist_ok=True)
        self.value_fn.save(os.path.join(path, 'value_fn'))

    def load(self, path: str) -> None:
        """Restore value function from `path/`."""
        import os
        self.value_fn.load(os.path.join(path, 'value_fn'))


class ADPAgent(ValueBasedAgent):
    """
    ADP-style agent using post-decision state bootstrapping.

    Training target: mc_return - cost  (future-only discounted return).
    Value function is trained on post-decision state features.
    Action generators evaluate Q(s,a) = C(s,a) + V'(s_post).
    """

    def update(self, transitions: list[Transition]) -> None:
        if len(transitions) == 0:
            return

        y = np.array([t.mc_return - t.cost for t in transitions])
        post_states = [t.post_state for t in transitions]
        # Episode ids as group labels for grouped-validation fits (vf_thinning).
        self.value_fn.set_fit_groups(
            np.fromiter((getattr(t, 'episode', -1) for t in transitions),
                        dtype=np.int64, count=len(transitions)))
        if getattr(self.value_fn, 'is_decomposed', False):
            # Two-head split: the travel head fits the travel part of the
            # future-only return, the mr head the remainder (getattr guards:
            # buffers pickled before the cost_travel fields existed).
            y_tv = np.array([getattr(t, 'mc_return_travel', 0.0)
                             - getattr(t, 'cost_travel', 0.0) for t in transitions])
            self.value_fn.fit_components(post_states, y - y_tv, y_tv)
        else:
            # fit_targets fits on the post-decision states; when the value fn has
            # the per-epoch baseline enabled it learns the advantage y - b(t) and
            # adds b(t) back on predict (Q reconstruction in the action gens
            # unchanged).
            self.value_fn.fit_targets(post_states, y)

        # Update prediction errors for buffer strategies
        if hasattr(self.value_fn, 'last_rank_errors') and self.value_fn.last_rank_errors is not None:
            for t, err in zip(transitions, self.value_fn.last_rank_errors):
                t.pred_error = float(err)
        else:
            v_pred = self.value_fn.predict([t.post_state for t in transitions])
            target_vals = np.array([t.mc_return - t.cost for t in transitions])
            for t, pred, tgt in zip(transitions, v_pred, target_vals):
                t.pred_error = abs(tgt - pred)


class DQNAgent(ValueBasedAgent):
    """
    Standard DQN agent using next-state TD bootstrapping.

    Training target (td_n=1, default): cost + γ·V(s_next; θ_prev).
    With td_n=n > 1: the n-step TD target Σ_{k<K} γ^k·cost_{t+k} + γ^K·V(s_{t+K}),
    read from the collection-time annotations `Transition.tdn_*` (assigned by
    `training.trainer._assign_nstep_td` — the buffer is sampled unordered, so
    successor chains cannot be rebuilt at update time). Transitions from
    pre-td_n pickles lack the annotations and fall back to TD(0) per row.
    Value function is trained on pre-decision state features.
    """

    def __init__(self, *args, td_n: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self._theta_prev: ValueFn | None = None
        self.td_n = int(td_n)

    def _td_targets(self, transitions: list[Transition], theta: ValueFn) -> np.ndarray:
        """TD target per transition under the value snapshot `theta`."""
        gamma = self.env.config.gamma
        if self.td_n > 1:
            # tdn_state is None at terminals (tdn_disc 0) — substitute
            # next_state so the batched predict stays rectangular; the zero
            # discount kills the substituted value.
            boot = [getattr(t, 'tdn_state', None) for t in transitions]
            v = theta.predict([b if b is not None else t.next_state
                               for b, t in zip(boot, transitions)])
            y = np.empty(len(transitions))
            for i, (t, vi) in enumerate(zip(transitions, v)):
                if hasattr(t, 'tdn_cost'):
                    y[i] = t.tdn_cost + t.tdn_disc * vi
                else:                                  # pre-td_n pickle → TD(0)
                    y[i] = t.cost + (0.0 if t.done else gamma * vi)
            return y
        v = theta.predict([t.next_state for t in transitions])
        return np.array([
            t.cost + (0.0 if t.done else gamma * v_i)
            for t, v_i in zip(transitions, v)
        ])

    def update(self, transitions: list[Transition]) -> None:
        if len(transitions) == 0:
            return

        self._theta_prev = copy.deepcopy(self.value_fn)
        y = self._td_targets(transitions, self._theta_prev)
        # Episode ids as group labels for grouped-validation fits (vf_thinning).
        self.value_fn.set_fit_groups(
            np.fromiter((getattr(t, 'episode', -1) for t in transitions),
                        dtype=np.int64, count=len(transitions)))
        # fit_targets on the PRE-decision states, so the optional advantage
        # baseline / symlog target transform compose for DQN exactly as for
        # ADP; with both off this is bit-identical to the old
        # fit(_feats(states), y).
        self.value_fn.fit_targets([t.state for t in transitions], y)

        # Update prediction errors for buffer strategies (vs the SAME targets
        # the fit just used)
        if hasattr(self.value_fn, 'last_rank_errors') and self.value_fn.last_rank_errors is not None:
            for t, err in zip(transitions, self.value_fn.last_rank_errors):
                t.pred_error = float(err)
        else:
            v_pred = self.value_fn.predict([t.state for t in transitions])
            for t, pred, tgt in zip(transitions, v_pred, y):
                t.pred_error = abs(tgt - pred)

    def save(self, path: str) -> None:
        """Save value function and theta_prev snapshot to `path/`."""
        import os, pickle
        super().save(path)
        if self._theta_prev is not None:
            with open(os.path.join(path, 'theta_prev.pkl'), 'wb') as f:
                pickle.dump(self._theta_prev, f)

    def load(self, path: str) -> None:
        """Restore value function and theta_prev snapshot from `path/`."""
        import os, pickle
        super().load(path)
        theta_path = os.path.join(path, 'theta_prev.pkl')
        if os.path.exists(theta_path):
            with open(theta_path, 'rb') as f:
                self._theta_prev = pickle.load(f)


class QMCAgent(Agent):
    """Monte-Carlo fitted-Q on STATE-ACTION pairs (agent_type 'qmc').

    One XGBoost regressor Q(s, a) over [flat state features (5N, +t) ⊕ per-asset
    action one-hot (4N)], trained on the full-horizon MC return `tr.mc_return`
    (current-step cost INCLUDED) — the state-action counterpart of ADPAgent's
    post-decision V'. Hypothesis (run-4 batch): a post-decision encoding makes
    acting and waiting look nearly identical in feature space (the post-state
    differs only in h/ell/r flags), so the euro-scale act-vs-wait difference
    drowns; giving the model the action explicitly may resolve it better.

    Action selection is the same steepest-descent single-asset-flip search as
    LocalSearchGenerator, but scored by Q DIRECTLY: no env cost / TAP /
    surrogate calls in the search (the immediate cost lives inside Q), so one
    sweep is a single batched model.predict — much cheaper per decision than
    ADP's search. Trainer compatibility comes from the `value_fn = self` shim
    (prefers_full_dataset / last_fit_metrics / _model are read off the agent
    itself). Full-MC targets only: `n_step` is fixed 0 and `bootstrap`
    truncation is unsupported (predict(states) raises)."""

    prefers_full_dataset: bool = True
    n_step: int = 0                    # read by _assign_mc_returns → full-horizon MC
    search_travel_model = None         # never used (no env cost calls in the search)

    DEFAULT_PARAMS = {
        'n_estimators': 10000,
        'max_depth': 12,
        'learning_rate': 0.2,
        'subsample': 0.8,
        'n_jobs': -1,
        'verbosity': 0,
        'early_stopping_rounds': 10,
    }

    def __init__(self, env: InfraEnv, xgb_params: dict | None = None,
                 finite_horizon: bool = True, target_transform: str = 'identity',
                 init_action_mode: str = 'empty', warmstart_policy: 'Agent | None' = None,
                 max_sweeps: int = 4):
        if target_transform not in ('identity', 'symlog'):
            raise ValueError(f"target_transform must be 'identity' or 'symlog', "
                             f"got {target_transform!r}")
        self.env = env
        self.finite_horizon = finite_horizon
        self.init_action_mode = init_action_mode
        self.warmstart_policy = warmstart_policy
        self.max_sweeps = int(max_sweeps)
        self._target_transform = target_transform
        params = {**self.DEFAULT_PARAMS, **(xgb_params or {})}
        import xgboost as xgb
        self._model = xgb.XGBRegressor(**params)
        self._params = params
        self._fitted = False
        self.last_fit_metrics: dict = {}
        # Trainer shim: _sample_batch/_vfa_metrics/_pin_agent_predict_threads all
        # read `agent.value_fn.<attr>`; pointing it at self exposes
        # prefers_full_dataset / last_fit_metrics / _model without a wrapper.
        self.value_fn = self

    # --- features ---------------------------------------------------------
    def _state_feats(self, states: list[State]) -> np.ndarray:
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
        return X

    @staticmethod
    def _action_onehot(actions: np.ndarray) -> np.ndarray:
        """(n, N) int actions → (n, 4N) one-hot, per-asset blocks [a_i=0..3]."""
        n, N = actions.shape
        oh = np.zeros((n, 4 * N), dtype=np.float64)
        cols = actions + 4 * np.arange(N)[None, :]
        oh[np.arange(n)[:, None], cols] = 1.0
        return oh

    def _xy_feats(self, states: list[State], actions: np.ndarray) -> np.ndarray:
        return np.concatenate([self._state_feats(states),
                               self._action_onehot(actions)], axis=1)

    def _transform(self, y: np.ndarray) -> np.ndarray:
        if self._target_transform == 'symlog':
            return np.sign(y) * np.log1p(np.abs(y))
        return y

    def _inverse(self, p: np.ndarray) -> np.ndarray:
        if self._target_transform == 'symlog':
            return np.sign(p) * np.expm1(np.abs(p))
        return p

    # --- acting -----------------------------------------------------------
    def act(self, state: State) -> np.ndarray:
        env = self.env
        N = env.config.n_assets
        feas = env.feasible_actions(state)                       # (N, 4) bool
        if self.init_action_mode == 'policy' and self.warmstart_policy is not None:
            a = np.asarray(self.warmstart_policy.act(state), dtype=np.int64).copy()
            infeas = ~feas[np.arange(N), a]
            a[infeas] = 0                                        # 'none' is always feasible
        else:
            a = np.zeros(N, dtype=np.int64)
        self.step_metrics = {}
        if not self._fitted:
            return a

        sfeat = self._state_feats([state])                       # (1, 5N[+1])
        for _ in range(self.max_sweeps):
            # All feasible single-asset flips from the incumbent (steepest descent).
            cands, moves = [], []
            for i in range(N):
                for v in range(4):
                    if v != a[i] and feas[i, v]:
                        c = a.copy()
                        c[i] = v
                        cands.append(c)
                        moves.append((i, v))
            if not cands:
                break
            A = np.stack([a] + cands)                            # incumbent first
            X = np.concatenate([np.repeat(sfeat, len(A), axis=0),
                                self._action_onehot(A)], axis=1)
            q = self._inverse(self._model.predict(X).astype(np.float64))
            best = int(np.argmin(q[1:]))
            if q[1 + best] < q[0]:
                a = cands[best]
            else:
                break                                            # local optimum
        return a

    # --- learning ---------------------------------------------------------
    def update(self, transitions: list[Transition]) -> None:
        if len(transitions) == 0:
            return
        import xgboost as xgb
        # Q target = full discounted return from (s, a), current cost included.
        y = np.array([t.mc_return for t in transitions], dtype=np.float64)
        X = self._xy_feats([t.state for t in transitions],
                           np.stack([t.action for t in transitions]).astype(np.int64))
        yt = self._transform(y)
        rng = np.random.default_rng(42)
        self._model = xgb.XGBRegressor(**self._params)
        n_val = max(1, int(0.1 * len(X)))
        idx = rng.permutation(len(X))
        self._model.fit(X[idx[n_val:]], yt[idx[n_val:]],
                        eval_set=[(X[idx[:n_val]], yt[idx[:n_val]])], verbose=False)
        self._fitted = True

        # Fit diagnostics on the RAW euro scale (comparable to XGBoostValueFn's).
        y_pred = self._inverse(self._model.predict(X).astype(np.float64))
        rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
        prmse = rmse / (abs(float(y.mean())) + 1e-12)
        n = len(y)
        true_ranks = np.argsort(np.argsort(y))
        pred_ranks = np.argsort(np.argsort(y_pred))
        rank_error = float(np.mean(np.abs(true_ranks - pred_ranks) / n))
        self.last_fit_metrics = {'prmse': prmse, 'rank_error': rank_error}
        print(f"proportional RMSE: {prmse:.4f}  |  rank error: {rank_error:.4f} (QMC)")

        # pred_error for the buffer eviction strategies
        for t, pred, tgt in zip(transitions, y_pred, y):
            t.pred_error = abs(tgt - pred)

    def predict(self, states: list[State]) -> np.ndarray:
        raise NotImplementedError(
            "QMCAgent has no state-only value estimate: Q is over (s, a). "
            "Use truncation_mode 'none'/'horizon_rollout' (full-MC targets), "
            "not 'bootstrap'.")

    # --- persistence ------------------------------------------------------
    def save(self, path: str) -> None:
        import os, pickle
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, 'qmc_q.pkl'), 'wb') as f:
            pickle.dump({'model': self._model, 'fitted': self._fitted}, f)

    def load(self, path: str) -> None:
        import os, pickle
        with open(os.path.join(path, 'qmc_q.pkl'), 'rb') as f:
            data = pickle.load(f)
        self._model = data['model']
        self._fitted = data['fitted']
