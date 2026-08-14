"""Action generation strategies."""
from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod

from env.mdp import State, InfraEnv
from agents.fn.value_fn import ValueFn


class ActionGenerator(ABC):
    @abstractmethod
    def generate(self, state: State, value_fn: ValueFn, env: InfraEnv,
                 rng: np.random.Generator | None = None,
                 init_action: np.ndarray | None = None,
                 travel_model=None) -> np.ndarray:
        """Returns action array shape (N,).

        `init_action` (optional, shape (N,)) is the action the search starts from.
        None ⇒ start from the do-nothing action (all zeros). Passing a heuristic's
        action ('policy' init) seeds a greedy search that can otherwise stall in a
        do-nothing local optimum. The seed is assumed feasible (it is the warmstart
        heuristic's own action); the search only ever moves to feasible candidates.

        `travel_model` (optional TravelCostModel): compute the c_travel term of
        every candidate's Q with this model instead of `env.travel_cost` —
        surrogate-in-search + exact-commit (report §3.1 I1). Batched: ONE
        `travel_cost_batch` call per sweep, mirroring the batched
        `value_fn.predict`. None ⇒ env's own travel path (default, unchanged).
        """


# ---------------------------------------------------------------------------
# Local search
# ---------------------------------------------------------------------------

class LocalSearchGenerator(ActionGenerator):
    """
    Greedy (steepest-descent) local search over single-asset deviations.
    Ranks actions by Q(s,a) = c_maint + c_risk + c_travel + V'(s_post).

    Each sweep evaluates *all* single-asset deviations from the current action
    in ONE batched `value_fn.predict` call, then commits the single best
    improving move (steepest descent), repeating until no move improves Q.

    This batching is the key throughput fix for tree-based value functions
    (XGBoost): a per-call `predict` carries a large fixed overhead
    (config_context + array-interface marshalling), so the old one-candidate-at-
    a-time evaluation spent ~80% of wall time in that fixed cost. Batching
    collapses ~30 predict calls per decision into one. (The neural VF is also
    faster batched, though less dramatically.)

    Behaviour note: the previous implementation used *first-improvement*
    (accept the first deviation that lowers Q, mutating the action mid-sweep).
    This version is *steepest-descent* (best deviation per sweep). Both are
    standard single-asset local searches over the same neighbourhood and the
    same Q; steepest-descent is the natural batched form and is generally at
    least as good. Results are therefore not bit-identical to the pre-batch
    code, but the policy class and termination (no improving single-asset move)
    are unchanged.
    """

    def __init__(self, n_restarts: int = 1, log_q_breakdown: bool = False):
        self.n_restarts = n_restarts
        # Opt-in diagnostic: when True, last_metrics carries the Q-component
        # decomposition (c_maint/c_risk/c_travel/V') for the chosen action vs the
        # do-nothing baseline at every decision. Off by default (zero overhead).
        self.log_q_breakdown = log_q_breakdown
        self.last_metrics: dict = {}

    def generate(self, state: State, value_fn: ValueFn, env: InfraEnv,
                 rng: np.random.Generator | None = None,
                 init_action: np.ndarray | None = None,
                 travel_model=None) -> np.ndarray:
        cfg = env.config
        feas = env.feasible_actions(state)  # (N, 4) bool — computed once
        n = cfg.n_assets
        self._n_candidates = 0

        # Search seed: do-nothing (zeros) unless a heuristic action is supplied.
        init = (np.zeros(n, dtype=int) if init_action is None
                else np.asarray(init_action, dtype=int))

        best_action = init.copy()
        best_q = self._batch_q(state, [init], value_fn, env, travel_model)[0]

        for _ in range(self.n_restarts):
            current_action = init.copy()
            current_q = best_q if self.n_restarts == 1 else \
                self._batch_q(state, [current_action], value_fn, env, travel_model)[0]

            improved = True
            while improved:
                improved = False
                # Build all single-asset deviations from current_action.
                candidates = []
                for i in range(n):
                    cur_a = current_action[i]
                    for a in range(1, 4):
                        if a == cur_a or not feas[i, a]:
                            continue
                        cand = current_action.copy()
                        cand[i] = a
                        candidates.append(cand)
                if not candidates:
                    break
                q_vals = self._batch_q(state, candidates, value_fn, env, travel_model)
                j = int(np.argmin(q_vals))
                if q_vals[j] < current_q:
                    current_q = float(q_vals[j])
                    current_action = candidates[j]
                    improved = True

            if current_q < best_q:
                best_q = current_q
                best_action = current_action

        self.last_metrics = {'n_candidates': self._n_candidates}
        if self.log_q_breakdown:
            self.last_metrics.update(
                _q_breakdown_metrics(state, best_action, value_fn, env))
        return best_action

    def _batch_q(self, state: State, actions: list[np.ndarray],
                 value_fn: ValueFn, env: InfraEnv,
                 travel_model=None) -> np.ndarray:
        """Vectorised Q(s,a) = C(s,a) + V'(s_post_a) over a list of actions.

        All post-decision states are predicted in ONE `value_fn.predict` call
        (the throughput-critical batching). With a `travel_model`, c_travel is
        ALSO batched — one `travel_cost_batch` call for all candidates (the
        surrogate-in-search fast path). Without one, c_travel is computed per
        candidate via env.travel_cost (hits the bounded TAP cache, so repeated
        post-states are cheap) — unchanged legacy behaviour.
        """
        self._n_candidates += len(actions)
        post_states = [env.post_decision_state(state, a, check=False)
                       for a in actions]
        v_preds = value_fn.predict(post_states)
        if travel_model is not None:
            mr = np.fromiter(
                (sum(env.maint_risk_cost(state, a)) for a in actions),
                dtype=np.float64, count=len(actions),
            )
            costs = mr + travel_model.travel_cost_batch(post_states)
        else:
            costs = np.fromiter(
                (env.immediate_cost(state, a, sp)
                 for a, sp in zip(actions, post_states)),
                dtype=np.float64, count=len(actions),
            )
        return costs + v_preds


# ---------------------------------------------------------------------------
# Sequential generator
# ---------------------------------------------------------------------------

class SequentialGenerator(ActionGenerator):
    """
    Process assets in random order; for each, pick best action given committed choices.
    Ranks by Q(s,a) = c_maint + c_risk + c_travel + V'(s_post).
    """

    def __init__(self, log_q_breakdown: bool = False):
        self.log_q_breakdown = log_q_breakdown
        self.last_metrics: dict = {}

    def generate(self, state: State, value_fn: ValueFn, env: InfraEnv,
                 rng: np.random.Generator | None = None,
                 init_action: np.ndarray | None = None,
                 travel_model=None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        cfg = env.config
        n = cfg.n_assets
        # Start from the do-nothing action unless a heuristic seed is supplied;
        # each asset is then re-optimised in random order given the others.
        action = (np.zeros(n, dtype=int) if init_action is None
                  else np.asarray(init_action, dtype=int).copy())
        feas = env.feasible_actions(state)  # (N, 4) bool — computed once
        order = rng.permutation(n)
        count = 0

        for i in order:
            candidates = []
            for a in range(4):
                if not feas[i, a]:
                    continue
                count += 1
                candidate = action.copy()
                candidate[i] = a
                s_post = env.post_decision_state(state, candidate, check=False)
                candidates.append((a, candidate, s_post))

            if not candidates:
                continue
            # Batch predict
            post_states = [c[2] for c in candidates]
            v_preds = value_fn.predict(post_states)
            if travel_model is not None:
                travel = travel_model.travel_cost_batch(post_states)
                costs = [sum(env.maint_risk_cost(state, c[1])) + tv
                         for c, tv in zip(candidates, travel)]
            else:
                costs = [env.immediate_cost(state, c[1], c[2]) for c in candidates]
            q_vals = [c + v for c, v in zip(costs, v_preds)]
            best_idx = int(np.argmin(q_vals))
            action[i] = candidates[best_idx][0]

        self.last_metrics = {'n_candidates': count}
        if self.log_q_breakdown:
            self.last_metrics.update(
                _q_breakdown_metrics(state, action, value_fn, env))
        return action


# ---------------------------------------------------------------------------
# Heuristic-portfolio generator
# ---------------------------------------------------------------------------

class PortfolioGenerator(ActionGenerator):
    """
    Learned selection over a portfolio of heuristic policies (hyper-heuristic).

    At every decision epoch each portfolio member proposes its full joint
    action a_k = pi_k(s); the candidate set is {a_k} (plus do-nothing and,
    when supplied, the `init_action` seed), and the generator commits
    argmin_k Q(s, a_k) = C(s, a_k) + V'(s_post_k). The paired ADP/DQN agent
    therefore *learns which heuristic to follow in which state* through its
    ordinary value-function updates — trainer, buffer, warmstart and
    checkpointing are all reused unchanged.

    Compared to LocalSearchGenerator this shrinks the effective action space
    from 4^N single-flip neighbourhoods to K expert proposals, so V' only has
    to rank a handful of qualitatively distinct post-states per decision
    (one batched `value_fn.predict`, a handful of TAP calls). Portfolio
    members must be stateless per-step policies (`act(state)` pure), which
    all `agents.heuristics` classes are.

    Proposals are sanitized per asset against `env.feasible_actions` (an
    infeasible per-asset entry falls back to 0 = do nothing) so members tuned
    on other regimes can never crash the strict feasibility check. Candidate
    order (policies, then do-nothing, then init seed) fixes deterministic
    argmin tie-breaking; duplicates are evaluated once, attributed to the
    first proposer.

    References
    ----------
    - Chang, H.S., Givan, R., Chong, E.K.P. (2004). "Parallel Rollout for
      Online Solution of Partially Observable Markov Decision Processes."
      Discrete Event Dynamic Systems 14(3):309-341. One-step lookahead over
      the max (here: min-cost) of multiple base policies' value estimates;
      with exact base-policy values the combined policy dominates every
      member — the policy-improvement property this generator approximates
      with the learned V'.
    - Burke, E.K., Gendreau, M., Hyde, M., Kendall, G., Ochoa, G., Özcan, E.,
      Qu, R. (2013). "Hyper-heuristics: a survey of the state of the art."
      Journal of the Operational Research Society 64(12):1695-1724. This is a
      selection hyper-heuristic: a high-level learned policy choosing among
      low-level heuristics per decision point.
    - Rice, J.R. (1976). "The Algorithm Selection Problem." Advances in
      Computers 15:65-118. The classical per-instance algorithm-selection
      framing, here applied per state rather than per instance.
    """

    def __init__(self, policies: list, names: list[str] | None = None,
                 include_do_nothing: bool = True, log_q_breakdown: bool = False):
        if not policies:
            raise ValueError("PortfolioGenerator requires at least one policy.")
        self.policies = list(policies)
        self.names = list(names) if names is not None else \
            [type(p).__name__ for p in self.policies]
        self.include_do_nothing = include_do_nothing
        self.log_q_breakdown = log_q_breakdown
        self.last_metrics: dict = {}

    def generate(self, state: State, value_fn: ValueFn, env: InfraEnv,
                 rng: np.random.Generator | None = None,
                 init_action: np.ndarray | None = None,
                 travel_model=None) -> np.ndarray:
        cfg = env.config
        n = cfg.n_assets
        feas = env.feasible_actions(state)  # (N, 4) bool — computed once
        idx = np.arange(n)

        # Candidate sources: portfolio members first (so a member proposing
        # do-nothing keeps its own attribution), then the do-nothing action
        # (source K), then the optional init seed (source K+1).
        candidates: list[np.ndarray] = []
        sources: list[int] = []
        seen: set[bytes] = set()

        def _add(a: np.ndarray, source: int) -> None:
            key = a.tobytes()
            if key not in seen:
                seen.add(key)
                candidates.append(a)
                sources.append(source)

        for k, policy in enumerate(self.policies):
            a = np.asarray(policy.act(state), dtype=int).copy()
            a[~feas[idx, a]] = 0  # per-asset infeasible proposal → do nothing
            _add(a, k)
        if self.include_do_nothing:
            _add(np.zeros(n, dtype=int), len(self.policies))
        if init_action is not None:
            a = np.asarray(init_action, dtype=int).copy()
            a[~feas[idx, a]] = 0
            _add(a, len(self.policies) + 1)

        # Q(s,a) = C(s,a) + V'(s_post), batched exactly like LocalSearch: ONE
        # value_fn.predict (and, with a travel_model, ONE travel_cost_batch).
        post_states = [env.post_decision_state(state, a, check=False)
                       for a in candidates]
        v_preds = value_fn.predict(post_states)
        if travel_model is not None:
            mr = np.fromiter(
                (sum(env.maint_risk_cost(state, a)) for a in candidates),
                dtype=np.float64, count=len(candidates),
            )
            costs = mr + travel_model.travel_cost_batch(post_states)
        else:
            costs = np.fromiter(
                (env.immediate_cost(state, a, sp)
                 for a, sp in zip(candidates, post_states)),
                dtype=np.float64, count=len(candidates),
            )
        q_vals = costs + v_preds
        j = int(np.argmin(q_vals))
        best_action = candidates[j]

        self.last_metrics = {
            'n_candidates': len(candidates),
            # which source won: 0..K-1 = portfolio member, K = do-nothing,
            # K+1 = the init_action seed
            'portfolio_choice': sources[j],
        }
        if self.log_q_breakdown:
            self.last_metrics.update(
                _q_breakdown_metrics(state, best_action, value_fn, env))
        return best_action


# ---------------------------------------------------------------------------
# Diagnostic helper (opt-in): per-decision Q-component decomposition
# ---------------------------------------------------------------------------

def _q_breakdown_metrics(state: State, chosen: np.ndarray,
                         value_fn: ValueFn, env: InfraEnv) -> dict:
    """Decompose Q = c_maint + c_risk + c_travel + V'(s_post) for the chosen
    action vs the do-nothing baseline, plus a compact state summary.

    Reveals whether the greedy argmin is driven by the immediate-cost terms or
    by V', and whether V' actually discriminates acting from not-acting on the
    on-policy distribution. ~2 extra TAP calls per decision (usually cached) —
    negligible next to the dozens local search already performs.
    """
    none = np.zeros_like(chosen)
    sp_none = env.post_decision_state(state, none, check=False)
    sp_chosen = env.post_decision_state(state, chosen, check=False)
    m_n, r_n, t_n = env.immediate_cost_components(state, none, sp_none)
    m_c, r_c, t_c = env.immediate_cost_components(state, chosen, sp_chosen)
    v_n = float(value_fn.predict([sp_none])[0])
    v_c = float(value_fn.predict([sp_chosen])[0])
    return {
        # chosen-action Q components
        'q_chosen':    m_c + r_c + t_c + v_c,
        'cmaint_chosen': m_c, 'crisk_chosen': r_c, 'ctravel_chosen': t_c,
        'vpost_chosen': v_c,
        # do-nothing baseline Q components
        'q_none':      m_n + r_n + t_n + v_n,
        'crisk_none':  r_n, 'ctravel_none': t_n, 'vpost_none': v_n,
        # V' spread between acting and not (≈0 ⇒ V' cannot tell them apart)
        'dvpost_chosen_vs_none': v_c - v_n,
        # state summary at this decision
        'n_act':    int(np.count_nonzero(chosen)),
        'mean_d':   float(state.d.mean()),
        'max_d':    float(state.d.max()),
        'n_failed': int(np.count_nonzero((state.d >= env.config.d_fail) & (state.h == 0))),
    }


# ---------------------------------------------------------------------------
# BDQ generator (stub)
# ---------------------------------------------------------------------------

class BDQGenerator:
    """
    Branched DQN with N independent heads, shared trunk.
    use_gat=True path not yet implemented.
    """

    def __init__(self, use_gat: bool = False):
        if use_gat:
            raise NotImplementedError("GAT-based BDQGenerator not yet implemented.")
        self.use_gat = use_gat

    def generate(self, state: State, value_fn: ValueFn, env: InfraEnv,
                 rng: np.random.Generator | None = None,
                 init_action: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError("BDQGenerator not yet implemented.")
