"""Surprise-prioritised Go-Explore restarts for PPO (exp4-collapse GOEX arm, 2026-10-13).

Robbert's design (decisions of 2026-10-13):

* Every training transition (s_t, a_t) is scored by its TD surprise
  delta_t = r_t + gamma V(s_{t+1}) - V(s_t) on a log scale,
  priority = log(1 + |delta_t| / sigma) with sigma = the critic's current return
  std (scale-free; an 80 B pair epoch scores ~2, an ordinary epoch ~0.01), and is
  stored in a bounded archive with probability min(1, priority / store_scale).
* When an episode is collected, with probability restart_prob it does NOT start at
  t = 0 but at an archived state (the env is restored there; noise keyed on its own
  CRN phase), sampled by rank-based priority (PER) blended with a staleness term
  (PLR): the longer an entry has not been re-scored, the more it is drawn.
* The first action of a restarted episode is constrained so the agent "does
  something else" than the archived action: NOT MORE renovations started than the
  archived action (new starts only among the archived starts) and AT LEAST ONE
  FEWER; if the archived action started no renovation at all, exactly one
  renovation is forced (chosen by the policy's own renovate probabilities).
  NOTE (Robbert): this filter does not generalise — if the archived state is one
  where the agent had been neglecting assets, "fewer renovations" explores the
  wrong direction; the do-nothing exception only covers the extreme case. It is
  what the exp4 collapse needs (the disasters are co-started closures), not a
  general exploration rule.
* An entry is RE-SCORED every time it is used for a restart, from the TD surprise
  of the new first transition, so stale disasters that the current policy handles
  fine fade from the archive. Staleness is logged (mean age of the archive and of
  the sampled entries, in episodes).

Closest literature: Go-Explore (Ecoffet et al. 2021: archive + restore + explore),
prioritised sweeping / prioritised experience replay (surprise-ordered attention,
Moore & Atkeson 1993; Schaul et al. 2016), Prioritised Level Replay (Jiang et al.
2021: value-error-prioritised restart conditions for PPO, with staleness), action
elimination (Zahavy et al. 2018). The combination is ours.
"""
from __future__ import annotations

import numpy as np

from env.mdp import InfraEnv, State


def priority_from_delta(delta: float, sigma: float) -> float:
    return float(np.log1p(abs(float(delta)) / max(float(sigma), 1e-9)))


def td_errors(rewards, values, gamma: float) -> np.ndarray:
    """delta_t = r_t + gamma v_{t+1} - v_t (last step bootstraps 0, as GAE does)."""
    r = np.asarray(rewards, dtype=np.float64); v = np.asarray(values, dtype=np.float64)
    nxt = np.append(v[1:], 0.0)
    return r + gamma * nxt - v


class GoExploreArchive:
    """Bounded archive of surprising (state, action) pairs."""

    def __init__(self, capacity: int = 512, store_scale: float = 1.0, alpha: float = 1.0,
                 staleness: float = 0.1, seed: int = 0):
        self.capacity = int(capacity)
        self.store_scale = float(store_scale)
        self.alpha = float(alpha)
        self.staleness = float(staleness)
        self.rng = np.random.default_rng(int(seed) + 0x60E7)   # own stream: never the global RNG
        self.states: list[State] = []
        self.t: list[int] = []
        self.actions: list[np.ndarray] = []
        self.priority: list[float] = []
        self.stored_ep: list[int] = []
        self.scored_ep: list[int] = []
        self.hits: list[int] = []
        self.n_stored = 0
        self.n_rescored = 0

    def __len__(self) -> int:
        return len(self.states)

    def maybe_store(self, state: State, t: int, action: np.ndarray, delta: float,
                    sigma: float, ep: int) -> bool:
        p = priority_from_delta(delta, sigma)
        if self.rng.random() >= min(1.0, p / self.store_scale):
            return False
        if len(self.states) >= self.capacity:
            k = int(np.argmin(self.priority))
            if self.priority[k] >= p:
                return False
            self._drop(k)
        self.states.append(state.copy()); self.t.append(int(t))
        self.actions.append(np.asarray(action, dtype=int).copy())
        self.priority.append(p); self.stored_ep.append(int(ep)); self.scored_ep.append(int(ep))
        self.hits.append(0); self.n_stored += 1
        return True

    def _drop(self, k: int) -> None:
        for lst in (self.states, self.t, self.actions, self.priority, self.stored_ep,
                    self.scored_ep, self.hits):
            del lst[k]

    def sample(self, ep: int) -> int | None:
        """Index of an entry: rank-based priority (PER) blended with staleness (PLR)."""
        n = len(self.states)
        if n == 0:
            return None
        order = np.argsort(-np.asarray(self.priority))          # rank 1 = highest priority
        rank = np.empty(n); rank[order] = np.arange(1, n + 1)
        w_prio = (1.0 / rank) ** self.alpha; w_prio /= w_prio.sum()
        age = np.asarray([ep - s for s in self.scored_ep], dtype=float)
        w_stale = age / age.sum() if age.sum() > 0 else np.full(n, 1.0 / n)
        w = (1.0 - self.staleness) * w_prio + self.staleness * w_stale
        k = int(self.rng.choice(n, p=w / w.sum()))
        self.hits[k] += 1
        return k

    def rescore(self, k: int, delta: float, sigma: float, ep: int) -> None:
        self.priority[k] = priority_from_delta(delta, sigma)
        self.scored_ep[k] = int(ep)
        self.n_rescored += 1

    def entry(self, k: int) -> tuple[State, int, np.ndarray]:
        return self.states[k].copy(), self.t[k], self.actions[k].copy()

    def metrics(self, ep: int) -> dict:
        n = len(self.states)
        if n == 0:
            return {'gox_archive': 0, 'gox_prio_mean': 0.0, 'gox_age_mean': 0.0}
        return {'gox_archive': n, 'gox_prio_mean': float(np.mean(self.priority)),
                'gox_age_mean': float(np.mean([ep - s for s in self.scored_ep]))}


def restart_first_action(agent, state: State, archived_action: np.ndarray, rng: np.random.Generator,
                         max_tries: int = 20) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Sample the first action of a restarted episode under the "do something else" rule.

    S = assets whose archived action STARTED a renovation. Rule: renovations may only
    start among S (not more) and at least one member of S must not renovate (at least
    one fewer); rejection-sampled from the policy under the mask that blocks
    renovation outside S, with a forced flip after `max_tries`. If S is empty, exactly
    one renovation is forced on an eligible asset drawn with the policy's own renovate
    probabilities. Returns (action, log_prob, value, mask) with the mask the action
    was drawn under, so the PPO update scores exactly the sampling distribution.
    """
    import torch
    REN = InfraEnv.ACTION_RENOVATE
    base = agent.action_mask(state)
    S = np.flatnonzero((np.asarray(archived_action) == REN) & base[:, REN])
    if S.size == 0:
        eligible = np.flatnonzero(base[:, REN])
        if eligible.size == 0:                       # nothing can start: plain sample
            return agent.act_with_info(state)
        with torch.no_grad():
            logits = agent.actor.forward(agent._state_to_tensor(state))[0]
            logits = logits.masked_fill(~torch.as_tensor(base), -1e9)
            p_ren = torch.softmax(logits, dim=-1)[:, REN].numpy()[eligible]
        p_ren = p_ren / p_ren.sum() if p_ren.sum() > 0 else np.full(len(eligible), 1.0 / len(eligible))
        j = int(eligible[rng.choice(len(eligible), p=p_ren)])
        mask = base.copy(); mask[:, REN] = False
        mask[j, :] = False; mask[j, REN] = True             # exactly one forced renovation
        return agent.act_with_info(state, mask=mask)
    mask = base.copy()
    outside = np.ones(len(mask), dtype=bool); outside[S] = False
    mask[outside, REN] = False                               # not more: starts only within S
    for _ in range(max_tries):
        a, lp, v, m = agent.act_with_info(state, mask=mask)
        if int((a[S] == REN).sum()) <= S.size - 1:          # at least one fewer
            return a, lp, v, m
    j = int(S[rng.integers(S.size)])                         # forced flip, mask kept consistent
    mask[j, REN] = False
    return agent.act_with_info(state, mask=mask)
