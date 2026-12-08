"""Monte Carlo Rollout Agent.

Selects actions by estimating Q(s, a) via forward rollouts under a base heuristic.
Serves as an anytime baseline / upper bound on heuristic policy quality.
"""
from __future__ import annotations

import math
import time

import numpy as np

from agents.base import Agent
from env.mdp import State, InfraEnv
from env.noise import keyed_philox
from env.travel_model import closure_config


def rollout_noise(
    seed: int,
    root_state: State,
    decision_t: int,
    rollout_idx: int,
    n_steps: int,
    n_assets: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministic per-rollout noise, keyed on (seed, root state, decision epoch,
    rollout index). Returns (u, eps), each shape (n_steps, n_assets):
      u   ~ Uniform[0, 1)  for the Gamma degradation increment
      eps ~ Normal(0, 1)   for the Wiener renovation step

    The key intentionally EXCLUDES the candidate action, so every candidate
    evaluated from the same root state during local search shares identical
    noise (common random numbers). The root state is hashed so that different
    decision states / episodes get independent scenarios, and `rollout_idx`
    separates the n_rollouts replicates. Fully reproducible with no stored
    rng state.

    The key is prefixed with the `"rollout"` phase tag so this stream is
    structurally independent from the real environment's `"training"` /
    `"evaluation"` transition streams (which use the same `keyed_philox`
    primitive) — an agent's internal rollouts can never replay the realized
    evaluation future. A single Philox generator produces the per-asset draws
    in one vectorized call.
    """
    g = keyed_philox(
        "rollout", seed, root_state.features().tobytes(), decision_t, rollout_idx
    )
    u = g.random((n_steps, n_assets))
    eps = g.standard_normal((n_steps, n_assets))
    return u, eps


def sequential_halving(arms, q_sample_fn, total_budget: int):
    """Best-arm identification by Sequential Halving (Karnin et al., 2013).

    `arms`            : list of candidate items (e.g. action arrays).
    `q_sample_fn(arm, n)` : returns the first `n` per-rollout cost samples for
                        `arm` (shape (n,)). Must be CRN-paired across arms (sample
                        r uses the same exogenous scenario for every arm) and
                        should cache, so repeated calls with growing `n` only draw
                        the incremental samples — that is how the budget is spent.
    `total_budget`    : total simulation budget B_s = M*|arms| (paper's notation).

    Lower mean cost = better. Runs ceil(log2 k) rounds; each round splits the
    round budget B/R equally among the surviving arms (cumulative draws), then
    keeps the better-scoring half. Returns the surviving arm (the argmin of the
    final mean cost). Deterministic given a deterministic `q_sample_fn`.
    """
    import math

    k = len(arms)
    if k <= 1:
        return arms[0]
    n_rounds = max(1, math.ceil(math.log2(k)))
    survivors = list(range(k))
    n_drawn = {i: 0 for i in survivors}
    means: dict[int, float] = {}

    for _ in range(n_rounds):
        if len(survivors) <= 1:
            break
        # Per-arm incremental allocation for this round (paper splits B/R among
        # the surviving arms each round). At least 1 sample so progress is made.
        delta = max(1, total_budget // (len(survivors) * n_rounds))
        for i in survivors:
            n_drawn[i] += delta
            q = q_sample_fn(arms[i], n_drawn[i])
            means[i] = float(np.mean(q))
        survivors.sort(key=lambda i: means[i])          # ascending cost
        survivors = survivors[: max(1, len(survivors) // 2)]

    winner = min(survivors, key=lambda i: means[i])
    return arms[winner]


class MonteCarloRolloutAgent(Agent):
    """
    Greedy local search where Q is estimated via Monte Carlo rollouts.

    Q(s, a) = immediate_cost(s, a) + E[discounted future cost under rollout_policy]

    Rollout noise is generated deterministically from a (seed, root state,
    decision epoch, rollout index) key — never from env.rng — so all candidate
    actions evaluated at a decision step share common random numbers. The agent
    holds no mutable rng state and never mutates env state or env.rng.
    """

    def __init__(
        self,
        rollout_policy: Agent,
        env: InfraEnv,
        n_rollouts: int = 30,
        rollout_horizon: int | None = None,
        seed: int = 0,
        action_threshold: float = 0.5,
        initial_action: str = 'policy',
        selection: str = 'adaptive',
        p_threshold: float = 0.02,
        min_rollouts: int = 20,
        max_rollouts: int | None = 100,
        rollout_batch: int = 5,
        value_fn=None,
        sh_budget_per_arm: int | None = None,
        travel_model=None,
        time_budget_seconds: float | None = None,
        time_budget_workers: int = 1,
        time_budget_episodes: int = 1,
        time_budget_safety: float = 0.95,
        rollout_zone_guard: bool = False,
    ):
        self.rollout_policy = rollout_policy
        self.env = env
        self.n_rollouts = n_rollouts
        # Optional TravelCostModel for the c_travel term of every Q estimate
        # (immediate costs at the root AND inside rollouts) — the surrogate-
        # rollout oracle of report §3.4 mechanism 1. The env itself stays exact;
        # this only changes what the *candidate evaluation* sees. Because all
        # candidates at a decision share both the CRN noise and the same model,
        # state-common surrogate bias cancels in the paired comparisons.
        # None ⇒ env's own travel path (default, bit-identical to before).
        self.travel_model = travel_model
        # Optional value function for truncated-rollout TAIL BOOTSTRAP. When set
        # (DCL's opt-in rollout_horizon=K path), each single rollout adds
        # gamma^(K+1) * V(s_trunc) at the truncation epoch instead of stopping at
        # zero, so a short rollout window still values the long-run cost-to-go.
        # When None (default; DCL's faithful rollout_horizon=None path and ALL the
        # active MC-rollout configs) the bootstrap term is never added and
        # behaviour is bit-identical to the value-function-free rollout.
        self.value_fn = value_fn
        # Rollout lookahead is a FIXED window measured from the decision epoch.
        # When unspecified we fall back to the planning-horizon length T (a
        # constant, t-independent window), NOT `T - t_next`.
        #
        # The old `T - t_next` behaviour is a bug: evaluation runs T + tail_epochs
        # (the tail can be as long as T itself), and for every tail epoch
        # `t_next >= T` makes `max_steps = T - t_next <= 0`. With no rollout the
        # agent degenerates to a pure immediate-cost minimiser, which always
        # picks "none" (renovation/repair cost up front), lets assets fail, and
        # the escalating risk cost explodes — the rollout ends up ~10x worse than
        # its own base policy. A fixed window keeps the lookahead long enough to
        # value renovation at every epoch, including the tail.
        self.rollout_horizon = (
            int(rollout_horizon) if rollout_horizon is not None
            else int(env.config.T)
        )
        self.seed = seed
        self.action_threshold = action_threshold
        self.initial_action = initial_action

        # --- Adaptive (sequential Wilcoxon) rollout budgeting --------------
        # selection='adaptive' (default): incumbent-vs-challenger comparisons
        #   stop early on a one-sided paired Wilcoxon signed-rank test over the
        #   shared CRN rollout differences (§ docs/adaptive_rollout_literature.md).
        #   p_threshold / min_rollouts / max_rollouts mirror Optuna's
        #   WilcoxonPruner (p_threshold / n_startup_steps) plus a budget cap. The
        #   defaults (p=0.02, min=20, max=100) are the chosen Pareto operating
        #   point from the p_threshold x min_rollouts sweep on instance_10p
        #   (~sub-1% mean cost regret at ~62% rollouts saved).
        # selection='fixed': legacy behaviour — every candidate gets exactly
        #   n_rollouts rollouts, then argmin.
        if selection not in ('fixed', 'adaptive', 'sequential_halving'):
            raise ValueError(
                "selection must be 'fixed', 'adaptive' or 'sequential_halving', "
                f"got {selection!r}"
            )
        self.selection = selection
        self.p_threshold = p_threshold
        self.min_rollouts = min_rollouts
        self.max_rollouts = max_rollouts if max_rollouts is not None else n_rollouts
        self.rollout_batch = max(1, rollout_batch)
        # Per-arm budget M for Sequential Halving (total B_s = M*|arms|). Defaults
        # to n_rollouts when unset.
        self.sh_budget_per_arm = int(sh_budget_per_arm) if sh_budget_per_arm else int(n_rollouts)
        if self.min_rollouts > self.max_rollouts:
            raise ValueError(
                f"min_rollouts ({self.min_rollouts}) > max_rollouts ({self.max_rollouts})"
            )

        # --- Search time guard (Robbert, 2026-12-08) ------------------------
        # Off by default (None): the search is a pure function of the seed, as before.
        # On: the run's wall-clock budget B (time_budget_seconds, e.g. the job walltime
        # minus a reserve) is spread evenly over its decision epochs. A worker runs one
        # episode at a time, so an episode gets B / ceil(episodes / workers) seconds
        # (= B x workers / episodes when the workers split the episodes into whole waves)
        # and a decision epoch b = safety x that / eval_length. Cumulative rule: decision t
        # of the episode may run until episode_start + b (t + 1) -- time banked by fast
        # earlier epochs is spent later, future time is never borrowed. Past the deadline
        # the search stops: an interrupted incumbent-vs-challenger test decides by the sign
        # of the mean paired difference of the samples drawn so far (as at max_rollouts;
        # ties keep the incumbent), and candidates not yet evaluated are skipped, so assets
        # not yet reached keep the base policy's action. The deadline is checked between
        # rollout batches, so a step can overrun by one batch; the next step then has less
        # time. NOTE: with the guard on, decisions depend on hardware speed (not a pure
        # function of the seed); step_metrics log every truncation.
        if time_budget_seconds is not None and selection != 'adaptive':
            raise ValueError("the search time guard needs rollout_selection='adaptive'")
        self.time_budget_seconds = (float(time_budget_seconds)
                                    if time_budget_seconds is not None else None)
        self.time_budget_workers = max(1, int(time_budget_workers))
        self.time_budget_episodes = max(1, int(time_budget_episodes))
        self.time_budget_safety = float(time_budget_safety)
        # Zone-cut guard INSIDE the simulated rollouts (Robbert, 2026-12-08): the base
        # policy's renovation starts that would split the zone set are deferred, as for
        # the safeguarded heuristics. The root decision search itself stays unguarded.
        # Off by default (bit-identical to before).
        self._rollout_guard = None
        if rollout_zone_guard:
            from agents.heuristics import ZoneCutGuard
            self._rollout_guard = ZoneCutGuard(env.network)
        self._ep_t0: float | None = None
        self._ep_len: int | None = None
        self._deadline: float | None = None
        self._truncated = False

    # ------------------------------------------------------------------
    # Search time guard
    # ------------------------------------------------------------------

    def step_budget_seconds(self, eval_length: int) -> float | None:
        """Seconds per decision epoch b (None when the guard is off)."""
        if self.time_budget_seconds is None:
            return None
        waves = math.ceil(self.time_budget_episodes / self.time_budget_workers)
        return self.time_budget_safety * self.time_budget_seconds / (waves * max(1, int(eval_length)))

    def on_episode_start(self, phase, episode_idx, base_seed, env=None, horizon=None) -> None:
        self._ep_t0 = time.monotonic()
        self._ep_len = int(horizon) if horizon else None

    def _arm_deadline(self, state: State) -> None:
        """Set this decision's deadline: episode start + b (t + 1)."""
        self._truncated = False
        if self.time_budget_seconds is None:
            self._deadline = None
            return
        if self._ep_t0 is None or (int(state.t) == 0 and self._ep_len is None):
            self._ep_t0 = time.monotonic()      # no harness hook: the episode starts now
        ep_len = self._ep_len or (int(self.env.config.T)
                                  + int(getattr(self.env, 'tail_epochs', 0) or 0))
        self._deadline = self._ep_t0 + self.step_budget_seconds(ep_len) * (int(state.t) + 1)

    def _out_of_time(self) -> bool:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self._truncated = True
            return True
        return False

    def _time_metrics(self, t_start: float) -> dict:
        if self.time_budget_seconds is None:
            return {}
        now = time.monotonic()
        return {'search_seconds': now - t_start, 'search_truncated': bool(self._truncated),
                'budget_slack_seconds': (self._deadline - now) if self._deadline is not None else None}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def act(self, state: State) -> np.ndarray:
        """Greedy local search over single-asset deviations, using MC Q estimates."""
        if self.selection == 'adaptive':
            return self._act_adaptive(state)
        if self.selection == 'sequential_halving':
            return self._act_sequential_halving(state)
        cfg = self.env.config
        n = cfg.n_assets
        feas = self.env.feasible_actions(state)  # (N, 4) bool
        # Assets below threshold may only do ACTION_NONE
        feas[state.d < self.action_threshold, 1:] = False
        _n_candidates = 0

        # Initial action: policy warm-start or empty (all zeros)
        if self.initial_action == 'policy':
            current_action = self.rollout_policy.act(state)
            current_action = np.where(
                feas[np.arange(n), current_action], current_action, self.env.ACTION_NONE
            )
        else:
            current_action = np.zeros(n, dtype=int)
        _n_candidates += 1
        current_q = self._estimate_q(state, current_action)

        improved = True
        while improved:
            improved = False
            for i in range(n):
                for a in range(4):
                    if a == current_action[i]:
                        continue
                    if not feas[i, a]:
                        continue
                    candidate = current_action.copy()
                    candidate[i] = a
                    _n_candidates += 1
                    q = self._estimate_q(state, candidate)
                    if q < current_q:
                        current_q = q
                        current_action = candidate
                        improved = True

        self.step_metrics = {'n_candidates': _n_candidates}
        return current_action

    # ------------------------------------------------------------------
    # Q estimation
    # ------------------------------------------------------------------

    def _estimate_q(self, state: State, action: np.ndarray) -> float:
        """
        Q(s, a) = immediate_cost(s, a) + mean future cost over N rollouts.

        immediate_cost = c_maint + c_risk + c_travel (deterministic given s, a).
        future_cost    = mean over rollouts of _single_rollout(s_post, t+1, max_steps).
        """
        cfg = self.env.config
        s_post = self.env.post_decision_state(state, action)
        immediate_cost = self.env.immediate_cost(state, action, s_post,
                                                 travel_model=self.travel_model)

        # Max remaining steps for rollout
        t_next = state.t + 1
        if self.rollout_horizon is not None:
            max_steps = self.rollout_horizon
        else:
            max_steps = cfg.T - t_next

        if max_steps <= 0:
            return immediate_cost

        # Monte Carlo future cost estimate. Noise is keyed on the root `state`
        # (shared across candidate actions) and the rollout index, giving CRN.
        future_cost = float(np.mean([
            self._single_rollout(s_post, t_next, max_steps, state, r)
            for r in range(self.n_rollouts)
        ]))

        return immediate_cost + future_cost

    # ------------------------------------------------------------------
    # Adaptive (sequential Wilcoxon) action selection
    # ------------------------------------------------------------------

    def _act_adaptive(self, state: State) -> np.ndarray:
        """Greedy local search where each incumbent-vs-challenger comparison
        stops early via a paired Wilcoxon signed-rank test over shared CRN
        rollouts. Identical search structure to `act`; only the Q comparison
        differs. Fully deterministic (same CRN keying, deterministic test)."""
        cfg = self.env.config
        n = cfg.n_assets
        feas = self.env.feasible_actions(state)  # (N, 4) bool
        feas[state.d < self.action_threshold, 1:] = False

        # Per-decision-epoch cache of computed Q samples, keyed by action bytes.
        # The incumbent's samples are reused across comparisons (CRN keys on the
        # root state, not the action), mirroring the fixed path's cached current_q.
        cache: dict[bytes, dict] = {}
        self._sim_count = 0
        _t_start = time.monotonic()
        self._arm_deadline(state)
        _n_candidates = 0

        if self.initial_action == 'policy':
            current_action = self.rollout_policy.act(state)
            current_action = np.where(
                feas[np.arange(n), current_action], current_action, self.env.ACTION_NONE
            )
        else:
            current_action = np.zeros(n, dtype=int)
        _n_candidates += 1

        # Round cap: unlike the fixed path (where current_q strictly decreases
        # so termination is guaranteed), the statistical accept decision is not
        # guaranteed transitive — a noisy accept could in principle cycle. Cap
        # the improving passes defensively. n full sweeps is far more than a
        # greedy local search ever needs in practice.
        max_rounds = max(2 * n, 8)
        improved = True
        rounds = 0
        while improved and rounds < max_rounds:
            improved = False
            rounds += 1
            for i in range(n):
                for a in range(4):
                    if a == current_action[i]:
                        continue
                    if not feas[i, a]:
                        continue
                    if self._out_of_time():
                        break
                    candidate = current_action.copy()
                    candidate[i] = a
                    _n_candidates += 1
                    if self._challenger_wins(state, candidate, current_action, cache):
                        current_action = candidate
                        improved = True

        self.step_metrics = {
            'n_candidates': _n_candidates,
            'n_rollout_sims': self._sim_count,
            'local_search_rounds': rounds,
            **self._time_metrics(_t_start),
        }
        return current_action

    def _q_samples(
        self, state: State, action: np.ndarray, n: int, cache: dict
    ) -> np.ndarray:
        """Return the first `n` per-rollout Q samples for (state, action),
        computing (and caching) any not yet drawn. Sample r uses CRN rollout
        index r, so samples are paired across candidate actions."""
        cfg = self.env.config
        key = action.tobytes()
        entry = cache.get(key)
        if entry is None:
            s_post = self.env.post_decision_state(state, action)
            immediate_cost = self.env.immediate_cost(state, action, s_post,
                                                     travel_model=self.travel_model)
            t_next = state.t + 1
            if self.rollout_horizon is not None:
                max_steps = self.rollout_horizon
            else:
                max_steps = cfg.T - t_next
            entry = {
                's_post': s_post,
                'immediate': immediate_cost,
                't_next': t_next,
                'max_steps': max_steps,
                'q': [],
            }
            cache[key] = entry

        q = entry['q']
        max_steps = entry['max_steps']
        while len(q) < n:
            r = len(q)
            if max_steps <= 0:
                q.append(entry['immediate'])
            else:
                q.append(entry['immediate'] + self._single_rollout(
                    entry['s_post'], entry['t_next'], max_steps, state, r
                ))
                self._sim_count += 1
        return np.asarray(q[:n], dtype=float)

    def _challenger_wins(
        self, state: State, challenger: np.ndarray, incumbent: np.ndarray, cache: dict
    ) -> bool:
        """Sequentially test whether `challenger` has strictly lower Q than
        `incumbent` using a one-sided paired Wilcoxon signed-rank stop on the
        shared-CRN differences. Returns True iff the challenger should replace
        the incumbent. Caps at max_rollouts; at the cap, decides by sign of the
        mean paired difference (ties favour the incumbent)."""
        from scipy.stats import wilcoxon

        n = min(self.min_rollouts, self.max_rollouts)
        while True:
            qc = self._q_samples(state, challenger, n, cache)
            qi = self._q_samples(state, incumbent, n, cache)
            diffs = qc - qi  # < 0 ⇒ challenger cheaper (better)

            mean_diff = float(diffs.mean())
            if np.allclose(diffs, 0.0):
                # Exact tie across all scenarios — never displace the incumbent.
                return False

            decided = False
            challenger_better = False
            # One-sided test "challenger better" (diff < 0), guarded by the mean
            # (Optuna's average-is-best safety check) so a near-zero or wrong-sign
            # mean can't trigger a spurious early decision.
            if mean_diff < 0:
                p = wilcoxon(diffs, alternative='less', zero_method='zsplit').pvalue
                if p < self.p_threshold:
                    decided, challenger_better = True, True
            elif mean_diff > 0:
                p = wilcoxon(diffs, alternative='greater', zero_method='zsplit').pvalue
                if p < self.p_threshold:
                    decided, challenger_better = True, False

            if decided:
                return challenger_better
            if n >= self.max_rollouts or self._out_of_time():
                # Budget (rollouts or search time) exhausted: decide by mean sign
                # (strict => ties keep the incumbent).
                return mean_diff < 0
            n = min(n + self.rollout_batch, self.max_rollouts)

    # ------------------------------------------------------------------
    # Sequential-Halving action selection
    # ------------------------------------------------------------------

    def _act_sequential_halving(self, state: State) -> np.ndarray:
        """Greedy local search where each pass picks the best neighbour by
        Sequential Halving + CRN over {incumbent} ∪ {feasible single-asset
        deviations}. Stops when the incumbent wins a pass (local optimum).

        SH over the local-search neighbourhood is the tractable analogue of the
        paper's SH over the full action set A_s, which is infeasible for the
        combinatorial 4^N joint action space. Same CRN keying as the other
        selection modes ⇒ fully deterministic."""
        cfg = self.env.config
        n = cfg.n_assets
        feas = self.env.feasible_actions(state)
        feas[state.d < self.action_threshold, 1:] = False

        cache: dict[bytes, dict] = {}
        self._sim_count = 0
        _n_candidates = 0

        if self.initial_action == 'policy':
            current_action = self.rollout_policy.act(state)
            current_action = np.where(
                feas[np.arange(n), current_action], current_action, self.env.ACTION_NONE
            )
        else:
            current_action = np.zeros(n, dtype=int)
        _n_candidates += 1

        def qfn(action, m):
            return self._q_samples(state, action, m, cache)

        max_rounds = max(2 * n, 8)
        improved = True
        rounds = 0
        while improved and rounds < max_rounds:
            improved = False
            rounds += 1
            arms = [current_action.copy()]
            for i in range(n):
                for a in range(4):
                    if a == current_action[i] or not feas[i, a]:
                        continue
                    cand = current_action.copy()
                    cand[i] = a
                    arms.append(cand)
            _n_candidates += len(arms) - 1
            if len(arms) == 1:
                break
            winner = sequential_halving(arms, qfn, self.sh_budget_per_arm * len(arms))
            if not np.array_equal(winner, current_action):
                current_action = winner
                improved = True

        self.step_metrics = {
            'n_candidates': _n_candidates,
            'n_rollout_sims': self._sim_count,
            'local_search_rounds': rounds,
        }
        return current_action

    # ------------------------------------------------------------------
    # Single rollout
    # ------------------------------------------------------------------

    def _single_rollout(
        self, s_post: State, t_start: int, max_steps: int,
        root_state: State, rollout_idx: int,
    ) -> float:
        """
        Simulate forward from s_post for max_steps epochs under rollout_policy.

        Noise is drawn once for this rollout from a (seed, root_state, decision
        epoch, rollout_idx) key, so all candidate actions evaluated at this
        decision step replay the identical scenario (common random numbers).
        Discount starts at gamma^1 (future relative to the current epoch).
        Returns total discounted future cost for one trajectory.
        """
        cfg = self.env.config
        current = s_post.copy()
        current.t = t_start - 1  # t_start is next epoch; current.t is the s_post epoch

        u_bank, eps_bank = rollout_noise(
            self.seed, root_state, root_state.t, rollout_idx, max_steps, cfg.n_assets
        )

        discount = cfg.gamma
        total = 0.0
        t = t_start

        # With a travel model, travel costs are evaluated in ONE batched call
        # after the dynamics loop (costs are pure observers — the trajectory
        # never depends on them). This replaces max_steps single-row surrogate
        # predicts (~0.5 ms fixed overhead each) with one batch predict — the
        # step-3 "batched rollout" unlock from the exp0_surr post-mortem, where
        # per-row overhead capped the DCL oracle speedup at 1.3x. The summation
        # below reproduces the per-step order exactly (cost_k = (maint+risk)_k
        # + travel_k, accumulated in step order), and batch predictions equal
        # single-row predictions bit-for-bit, so Q values are unchanged.
        _batched = self.travel_model is not None
        if _batched:
            _mr, _kappas, _discounts = [], [], []

        for k in range(max_steps):
            # Get heuristic action; mask infeasible choices to ACTION_NONE
            raw_action = self.rollout_policy.act(current)
            feas = self.env.feasible_actions(current)
            action = np.where(
                feas[np.arange(cfg.n_assets), raw_action],
                raw_action,
                InfraEnv.ACTION_NONE,
            )
            if self._rollout_guard is not None:
                action = self._rollout_guard.filter(action, current)

            # Post-decision state
            s_post_step = self.env.post_decision_state(current, action)
            if _batched:
                c_maint, c_risk = self.env.maint_risk_cost(current, action)
                _mr.append(c_maint + c_risk)
                _kappas.append(closure_config(s_post_step))
                _discounts.append(discount)
            else:
                cost = self.env.immediate_cost(current, action, s_post_step)
                total += discount * cost
            discount *= cfg.gamma

            # Stochastic transition to next state using this rollout's CRN noise
            current, t = self.env.stochastic_transition(
                s_post_step, t, (u_bank[k], eps_bank[k])
            )

        if _batched and _kappas:
            travel = self.travel_model.cost_from_config_batch(np.stack(_kappas))
            for d, mr, tv in zip(_discounts, _mr, travel):
                total += d * (mr + tv)

        # Optional VFA tail bootstrap (DCL's truncated-rollout path). `discount`
        # here equals gamma^(max_steps+1), the correct weight for the cost-to-go
        # of `current` (the pre-decision state at the truncation epoch) relative
        # to the decision epoch. None ⇒ value-function-free (term omitted).
        if self.value_fn is not None:
            total += discount * float(self.value_fn.predict([current])[0])

        return total

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """No mutable state: rollout noise is fully determined by (seed, state, t)."""
        import os
        os.makedirs(path, exist_ok=True)

    def load(self, path: str) -> None:
        """No mutable state to restore (rollout noise is key-derived)."""
        pass


class SequentialMCRolloutAgent(MonteCarloRolloutAgent):
    """
    Sequential per-asset action selection with MC rollout Q estimates.

    Processes assets in index order (0, 1, ..., N-1), picking the best
    action for each given already-committed choices for earlier assets.
    Mirrors SequentialGenerator logic but with MC rollout Q estimation.
    """

    def act(self, state: State) -> np.ndarray:
        """Sequential per-asset action selection using MC Q estimates."""
        if self.selection == 'adaptive':
            return self._act_adaptive_sequential(state)
        if self.selection == 'sequential_halving':
            return self._act_sequential_halving_sequential(state)
        cfg = self.env.config
        n = cfg.n_assets
        feas = self.env.feasible_actions(state)  # (N, 4) bool
        feas[state.d < self.action_threshold, 1:] = False

        # Initial action: policy warm-start or empty (all zeros)
        if self.initial_action == 'policy':
            action = self.rollout_policy.act(state)
            action = np.where(
                feas[np.arange(n), action], action, self.env.ACTION_NONE
            )
        else:
            action = np.zeros(n, dtype=int)
        n_candidates = 0

        for i in range(n):
            # Baseline = asset i's current action (0 under 'empty' init, the
            # warm-start policy's choice under 'policy' init). best_a must track
            # the action that produced best_q — initialising it to 0 while
            # measuring best_q at a non-zero current action[i] silently commits
            # ACTION_NONE whenever no deviation improves, which corrupted the
            # 'policy' init variant.
            best_a = int(action[i])
            best_q = self._estimate_q(state, action)
            n_candidates += 1
            for a in range(4):
                if a == best_a or not feas[i, a]:
                    continue
                candidate = action.copy()
                candidate[i] = a
                n_candidates += 1
                q = self._estimate_q(state, candidate)
                if q < best_q:
                    best_q = q
                    best_a = a
            action[i] = best_a

        self.step_metrics = {'n_candidates': n_candidates}
        return action

    def _act_adaptive_sequential(self, state: State) -> np.ndarray:
        """Adaptive counterpart of `act`: per-asset, each deviation challenges
        the asset's current best action via the same paired-Wilcoxon early stop
        as the local-search agent. The incumbent for asset i is the best action
        committed so far; a challenger replaces it only if it wins the test."""
        cfg = self.env.config
        n = cfg.n_assets
        feas = self.env.feasible_actions(state)  # (N, 4) bool
        feas[state.d < self.action_threshold, 1:] = False

        cache: dict[bytes, dict] = {}
        self._sim_count = 0
        _t_start = time.monotonic()
        self._arm_deadline(state)

        if self.initial_action == 'policy':
            action = self.rollout_policy.act(state)
            action = np.where(
                feas[np.arange(n), action], action, self.env.ACTION_NONE
            )
        else:
            action = np.zeros(n, dtype=int)
        n_candidates = 0

        for i in range(n):
            best_a = int(action[i])
            n_candidates += 1
            for a in range(4):
                if a == best_a or not feas[i, a]:
                    continue
                if self._out_of_time():
                    break
                candidate = action.copy()
                candidate[i] = a
                n_candidates += 1
                # Compare candidate against the asset's current best (incumbent
                # = `action` with asset i set to best_a).
                incumbent = action.copy()
                incumbent[i] = best_a
                if self._challenger_wins(state, candidate, incumbent, cache):
                    best_a = a
            action[i] = best_a

        self.step_metrics = {
            'n_candidates': n_candidates,
            'n_rollout_sims': self._sim_count,
            **self._time_metrics(_t_start),
        }
        return action

    def _act_sequential_halving_sequential(self, state: State) -> np.ndarray:
        """Sequential-Halving counterpart of `act`: per asset, pick the best of
        the (feasible) actions for that asset via SH + CRN, holding earlier
        assets at their committed choice and completing later assets with the
        base policy inside each rollout. |arms| ≤ 4 per asset."""
        cfg = self.env.config
        n = cfg.n_assets
        feas = self.env.feasible_actions(state)
        feas[state.d < self.action_threshold, 1:] = False

        cache: dict[bytes, dict] = {}
        self._sim_count = 0

        if self.initial_action == 'policy':
            action = self.rollout_policy.act(state)
            action = np.where(
                feas[np.arange(n), action], action, self.env.ACTION_NONE
            )
        else:
            action = np.zeros(n, dtype=int)
        n_candidates = 0

        def qfn(act_arr, m):
            return self._q_samples(state, act_arr, m, cache)

        for i in range(n):
            arms = []
            for a in range(4):
                if not feas[i, a]:
                    continue
                cand = action.copy()
                cand[i] = a
                arms.append(cand)
            n_candidates += len(arms)
            if not arms:
                continue
            winner = sequential_halving(arms, qfn, self.sh_budget_per_arm * len(arms))
            action = winner

        self.step_metrics = {
            'n_candidates': n_candidates,
            'n_rollout_sims': self._sim_count,
        }
        return action
