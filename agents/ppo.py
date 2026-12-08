"""PPO agent for infrastructure maintenance scheduling."""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Iterator, TYPE_CHECKING

from agents.base import Agent
from agents.fn.policy import PolicyNetwork
from agents.fn.value_net import ValueNetwork
from env.mdp import State
from env.zone_pairs import pair_hit, partner_matrix

if TYPE_CHECKING:
    from env.mdp import InfraEnv


# ---------------------------------------------------------------------------
# Running mean/std (for return / value normalization)
# ---------------------------------------------------------------------------

class _RunningMeanStd:
    """Welford running mean/variance, updated one batch (rollout) at a time."""

    def __init__(self) -> None:
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: float = 1e-4  # tiny prior count avoids div-by-zero

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        b_mean = float(x.mean())
        b_var = float(x.var())
        b_count = x.size
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean += delta * b_count / tot
        m_a = self.var * self.count
        m_b = b_var * b_count
        m2 = m_a + m_b + delta * delta * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var)) + 1e-8


class _PopArtStats:
    """PopArt return statistics (Hessel et al. 2019; exp4-collapse POPART arm):
    debiased EMAs of the first two moments of the batch returns, updated once
    per rollout batch (beta is per update, not per gradient step). Same
    attribute surface as _RunningMeanStd (mean / var / std / update); the
    agent rescales the critic head whenever (mean, std) move so that the
    critic's RAW-unit predictions are preserved across the update
    (`PPOAgent._update_return_stats`). With a Welford tracker the head is not
    rescaled and every statistics shift jumps the raw values the GAE uses."""

    def __init__(self, beta: float = 0.05) -> None:
        self.beta = float(beta)
        self.m1: float = 0.0
        self.m2: float = 1.0
        self.n_updates: int = 0
        self.mean: float = 0.0
        self.var: float = 1.0

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        b = self.beta
        self.m1 = (1.0 - b) * self.m1 + b * float(x.mean())
        self.m2 = (1.0 - b) * self.m2 + b * float(np.mean(x * x))
        self.n_updates += 1
        corr = 1.0 - (1.0 - b) ** self.n_updates
        m1 = self.m1 / corr
        m2 = self.m2 / corr
        self.mean = m1
        self.var = max(m2 - m1 * m1, 1e-8)

    @property
    def std(self) -> float:
        return float(np.sqrt(self.var)) + 1e-8


class _RunningMeanStdVec:
    """Column-wise Welford mean/variance for (rows, K) return matrices (DECOMP
    arm: one column per asset head + the travel head). The std is floored so a
    head whose returns barely vary (an asset the policy never touches) does not
    blow its standardized target up."""

    def __init__(self, k: int, std_floor: float = 1e-2) -> None:
        self.mean = np.zeros(k)
        self.var = np.ones(k)
        self.count: float = 1e-4
        self.std_floor = float(std_floor)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        b_mean, b_var, b_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta * delta * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> np.ndarray:
        return np.maximum(np.sqrt(self.var), self.std_floor)


def symlog(x: float) -> float:
    """sign(x) * ln(1 + |x|) (exp4-collapse SYMLOG arm: the per-step training
    reward becomes -symlog(cost / cost_scale); evaluation stays in euros)."""
    return float(np.sign(x) * np.log1p(abs(x)))


# ---------------------------------------------------------------------------
# RolloutBuffer
# ---------------------------------------------------------------------------

@dataclass
class _Batch:
    states: 'torch.Tensor'        # (B, input_dim)
    actions: 'torch.Tensor'       # (B, N)
    masks: 'torch.Tensor'         # (B, N, 4) bool
    old_log_probs: 'torch.Tensor' # (B,)
    advantages: 'torch.Tensor'    # (B,)
    returns: 'torch.Tensor'       # (B,)


class RolloutBuffer:
    """Stores one episode of on-policy experience."""

    def __init__(self) -> None:
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.old_log_probs: list[float] = []
        self.values: list[float] = []
        self._advantages: np.ndarray | None = None
        self._returns: np.ndarray | None = None
        # exp4-collapse diagnostic: epochs in which a zone-splitting asset pair
        # was closed at once (post-decision), summed over the buffer's episodes.
        self.pair_hits: int = 0
        # Go-Explore (training/goexplore.py): pre-decision State copies, kept
        # only when the trainer asks for them (archive candidates), and the
        # archive entry this episode restarted from (None = started at t = 0).
        self.state_objs: list = []
        self.restart_entry: int | None = None
        # DECOMP arm (critic_mode='asset'): per-step (N+1,) component rewards
        # (own maintenance + risk per asset, then the network travel), and the
        # per-asset advantages (T, N) / per-head returns (T, N+1) that
        # PPOAgent.finish_rollout computes. Empty / None on every other arm.
        self.comp_rewards: list[np.ndarray] = []
        self._adv_mat: np.ndarray | None = None
        self._ret_mat: np.ndarray | None = None

    def append(
        self,
        state_feat: np.ndarray,
        action: np.ndarray,
        mask: np.ndarray,
        reward: float,
        log_prob: float,
        value: float,
    ) -> None:
        self.states.append(state_feat)
        self.actions.append(action.copy())
        self.masks.append(mask.copy())
        self.rewards.append(reward)
        self.old_log_probs.append(log_prob)
        self.values.append(value)

    def compute_gae(
        self, last_value: float, gamma: float, lam: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """GAE backward pass. Returns (advantages, returns), shape (T,)."""
        T = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        values = np.array(self.values, dtype=np.float32)
        rewards = np.array(self.rewards, dtype=np.float32)

        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_val - values[t]
            gae = delta + gamma * lam * gae
            advantages[t] = gae

        returns = advantages + values
        self._advantages = advantages
        self._returns = returns
        return advantages, returns

    def mini_batches(self, batch_size: int) -> Iterator[_Batch]:
        """Yield shuffled mini-batches as _Batch namedtuples."""
        import torch
        T = len(self.states)
        idx = np.random.permutation(T)

        states_arr = np.stack(self.states).astype(np.float32)
        actions_arr = np.stack(self.actions)
        masks_arr = np.stack(self.masks)
        old_lp_arr = np.array(self.old_log_probs, dtype=np.float32)
        adv_arr = self._advantages.astype(np.float32)
        ret_arr = self._returns.astype(np.float32)

        # Normalize advantages
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

        for start in range(0, T, batch_size):
            b = idx[start: start + batch_size]
            yield _Batch(
                states=torch.tensor(states_arr[b]),
                actions=torch.tensor(actions_arr[b], dtype=torch.long),
                masks=torch.tensor(masks_arr[b]),
                old_log_probs=torch.tensor(old_lp_arr[b]),
                advantages=torch.tensor(adv_arr[b]),
                returns=torch.tensor(ret_arr[b]),
            )

    def __len__(self) -> int:
        return len(self.states)

    @staticmethod
    def merge(buffers: 'list[RolloutBuffer]') -> 'RolloutBuffer':
        """Concatenate per-episode buffers into one update batch.

        Each buffer must already have compute_gae() done (advantages/returns
        are per-episode quantities — bootstrapping never crosses episode
        boundaries). The merged buffer feeds ONE update_ppo call: advantage
        normalization and mini-batch shuffling then operate over the whole
        batch, which is standard PPO batching (old_log_probs come from the
        collection policy, exactly what the clipped ratio expects)."""
        merged = RolloutBuffer()
        for b in buffers:
            if b._advantages is None:
                raise ValueError("merge() requires compute_gae() per episode first.")
            merged.states += b.states
            merged.actions += b.actions
            merged.masks += b.masks
            merged.rewards += b.rewards
            merged.old_log_probs += b.old_log_probs
            merged.values += b.values
            merged.pair_hits += int(getattr(b, 'pair_hits', 0))
            merged.state_objs += list(getattr(b, 'state_objs', []))
        merged._advantages = np.concatenate([b._advantages for b in buffers])
        merged._returns = np.concatenate([b._returns for b in buffers])
        if all(getattr(b, '_adv_mat', None) is not None for b in buffers):
            merged.comp_rewards = [r for b in buffers for r in b.comp_rewards]
            merged._adv_mat = np.concatenate([b._adv_mat for b in buffers])
            merged._ret_mat = np.concatenate([b._ret_mat for b in buffers])
        return merged


# ---------------------------------------------------------------------------
# PPOAgent
# ---------------------------------------------------------------------------

class PPOAgent(Agent):
    """
    On-policy PPO agent.

    Actor: PolicyNetwork (reused from actor_critic.py), outputs (B, N, 4) logits.
    Critic: ValueNetwork, outputs scalar V(s).
    Joint log-prob = sum of per-asset log-probs (actions are conditionally independent).
    """

    def __init__(
        self,
        env: 'InfraEnv',
        input_dim: int,
        n_assets: int,
        n_actions: int = 4,
        hidden_dims: list[int] | None = None,
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        gae_lambda: float = 0.95,
        ppo_epochs: int = 4,
        mini_batch_size: int = 256,
        finite_horizon: bool = True,
        actor_arch: str = 'flat',
        pair_mask: bool = False,
        value_norm: str = 'welford',
        popart_beta: float = 0.05,
        ar_order: 'np.ndarray | list[int] | None' = None,
        anchor_kl_target: float = 0.02,
        anchor_beta: float = 0.5,
        critic_mode: str = 'joint',
        actor_asset_id: str = 'index',
        actor_hidden_dims: list[int] | None = None,
        zone_guard: bool = False,
        travel_transform: str = 'none',
        travel_symlog_scale: float = 10.0,
    ):
        if critic_mode not in ('joint', 'asset'):
            raise ValueError(f"critic_mode must be 'joint' or 'asset', got {critic_mode!r}")
        if critic_mode == 'asset' and actor_arch == 'ar':
            raise ValueError("critic_mode='asset' needs a factorised actor ('flat' or 'per_asset')")
        if actor_arch not in ('flat', 'per_asset', 'ar', 'per_asset_coord'):
            raise ValueError(f"actor_arch must be 'flat', 'per_asset', 'ar' or 'per_asset_coord', "
                             f"got {actor_arch!r}")
        # actor_arch='per_asset_coord' runs with either critic (PERASSET_CO_T = the gate with the joint
        # critic, bcnmg-ablation 2026-11-16); the joint path scores codes via _asset_log_probs.
        if actor_asset_id != 'index' and actor_arch != 'per_asset':
            raise ValueError("actor_asset_id applies to actor_arch='per_asset' only")
        if value_norm not in ('welford', 'popart'):
            raise ValueError(f"value_norm must be 'welford' or 'popart', got {value_norm!r}")
        if zone_guard and actor_arch not in ('flat', 'per_asset', 'per_asset_coord'):
            raise ValueError("zone_guard needs a factorised actor ('flat', 'per_asset' or 'per_asset_coord')")
        if zone_guard and pair_mask:
            raise ValueError("zone_guard supersedes pair_mask; set only one")
        if travel_transform not in ('none', 'symlog'):
            raise ValueError(f"travel_transform must be 'none' or 'symlog', got {travel_transform!r}")
        if travel_transform != 'none' and critic_mode != 'asset':
            raise ValueError("travel_transform applies to critic_mode='asset' only "
                             "(the joint critic has reward_transform)")
        if not travel_symlog_scale > 0:
            raise ValueError(f"travel_symlog_scale must be > 0, got {travel_symlog_scale!r}")
        if hidden_dims is None:
            hidden_dims = [256, 256]
        # T_WIDE control (2026-11-03): actor-only width; None = hidden_dims (the
        # critic always uses hidden_dims)
        actor_hidden = list(actor_hidden_dims) if actor_hidden_dims else hidden_dims
        self._env = env
        self.n_assets = n_assets
        self.n_actions = n_actions
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.gae_lambda = gae_lambda
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.finite_horizon = finite_horizon
        self.input_dim = input_dim

        # --- exp4-collapse (2026-10-07) ----------------------------------
        # Zone-splitting asset pairs (env/zone_pairs.py): always known to the
        # agent (pickled into the spawn workers with it) for the `pair_hits`
        # diagnostic; `pair_mask=True` (MASK arm) additionally forbids closing
        # both assets of a pair at once — see action_mask / _resolve_pairs.
        # Closure = renovation (action 2 / h > 0).
        self.zone_pairs = [tuple(int(k) for k in p) for p in env.zone_pairs]
        self.pair_partner = partner_matrix(self.zone_pairs, n_assets)
        self.pair_members = np.flatnonzero(self.pair_partner.any(axis=1))
        self.pair_mask = bool(pair_mask)
        # PADC_GUARD arm (2026-11-15, RL Paper padc-sf-diagnosis-2026-11-15.md): the
        # heuristics' zone-cut guard (agents.heuristics.ZoneCutGuard) applied to the PPO
        # sampler. A renovation start whose closure, together with the assets under
        # renovation and the starts admitted before it this epoch, splits the zone set is
        # masked; assets are visited most-degraded first (the heuristic guard's order).
        # Exact: see _guard_resolve. None = today's sampler.
        self._zguard = None
        if zone_guard:
            from agents.heuristics import ZoneCutGuard
            self._zguard = ZoneCutGuard(env.network)
        self.zone_guard_blocks = 0          # diagnostic: sampled starts the guard re-drew
        # Training-reward transform (SYMLOG arm): set by set_reward_transform;
        # 'none' keeps reward = -cost literally (bit-identical default path).
        self.reward_transform = 'none'
        self.reward_cost_scale: float | None = None
        # ANCHOR arm (2026-10-15, Wouter's option 4): a frozen copy of the best
        # actor so far; update_ppo adds anchor_beta * KL(pi_anchor || pi_theta)
        # (per asset, summed) and adapts beta towards anchor_kl_target per asset.
        # anchor_state None = no penalty = today's loss exactly.
        self.anchor_kl_target = float(anchor_kl_target)
        self.anchor_beta = float(anchor_beta)
        self.anchor_state: dict | None = None
        self._anchor_actor = None
        self.anchor_refreshes = 0

        self.actor_arch = actor_arch
        self.actor_asset_id = actor_asset_id
        if actor_arch == 'ar':
            # Autoregressive per-asset actor (AR arm): assets decided one by
            # one in a fixed order; each decision sees the committed prefix.
            from agents.fn.policy import ARPolicyNetwork
            self.actor = ARPolicyNetwork(
                input_dim=input_dim,
                n_assets=n_assets,
                n_actions=n_actions,
                hidden_dims=actor_hidden,
                lr=actor_lr,
                order=ar_order,
            )
        elif actor_arch == 'per_asset':
            # Shared per-asset MLP (the _asset_features/NNPolicy architecture);
            # same forward/_model/_optimizer surface as PolicyNetwork.
            from agents.fn.policy import PerAssetPolicyNetwork
            static = None
            if actor_asset_id == 'static':
                # identity features of the 'static' encoding (2026-11-03): the
                # DECOMP critic's four + the single-closure travel cost, each / mean
                cfg_ = env.config
                cc = (np.zeros(n_assets) if cfg_.single_closure_cost is None
                      else np.asarray(cfg_.single_closure_cost, dtype=np.float64))
                static = np.stack([cfg_.c_ren, cfg_.asset_lengths_m,
                                   1.0 / np.broadcast_to(np.asarray(cfg_.mu_h, dtype=np.float64),
                                                         (n_assets,)),
                                   cfg_.risk_rate(), cc], axis=1).astype(np.float64)
                mu = static.mean(axis=0)
                static = static / np.where(mu > 0, mu, 1.0)
            self.actor = PerAssetPolicyNetwork(
                input_dim=input_dim,
                n_assets=n_assets,
                n_actions=n_actions,
                hidden_dims=actor_hidden,
                lr=actor_lr,
                asset_id=actor_asset_id,
                asset_static=static,
            )
        elif actor_arch == 'per_asset_coord':
            # PADC_CO arm: per-asset proposal + keep/defer coordination gate
            from agents.fn.policy import PerAssetCoordPolicyNetwork
            self.actor = PerAssetCoordPolicyNetwork(
                input_dim=input_dim,
                n_assets=n_assets,
                n_actions=n_actions,
                hidden_dims=actor_hidden,
                lr=actor_lr,
                closure_cost=env.config.single_closure_cost,
            )
        else:
            self.actor = PolicyNetwork(
                input_dim=input_dim,
                n_assets=n_assets,
                n_actions=n_actions,
                hidden_dims=actor_hidden,
                lr=actor_lr,
            )
        self.critic = ValueNetwork(input_dim=input_dim, hidden_dims=hidden_dims)
        import torch
        self._critic_lr = critic_lr  # stored for curriculum_reset_critic in PPOTrainer
        self._critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        # --- Normalization (see fix note) ---------------------------------
        # The critic regresses to discounted returns of magnitude ~1e10-1e11
        # (rewards are -cost in euros). A plain-MSE MLP cannot fit targets of
        # that scale (loss ~1e20, grad-clipped steps never move the net), so the
        # critic collapses to a near-constant -> GAE advantages are noise -> the
        # policy never learns. This is the same scale pathology that broke the
        # ADP NeuralValueFn. Fix:
        #   (1) Value normalization: the critic predicts a STANDARDIZED value
        #       v_norm; raw value = v_norm * ret_std + ret_mean. The running
        #       return stats are updated once per rollout. Raw values are used
        #       everywhere GAE needs them (collection, bootstrap); the critic
        #       MSE loss is computed in normalized space (O(1) targets).
        #   (2) Input scaling: state.features() mixes columns in [0,1] (d, h,
        #       ell, r) with n_fail in [0, T]. We rescale the n_fail block by
        #       1/T so every input column is ~O(1) (t is already normalized in
        #       _state_to_tensor). Static, stateless, deterministic.
        self.value_norm = value_norm
        self._ret_rms = (_PopArtStats(popart_beta) if value_norm == 'popart'
                         else _RunningMeanStd())
        feat_scale = np.ones(input_dim, dtype=np.float32)
        T = max(int(self._env.config.T), 1)
        feat_scale[4 * n_assets:5 * n_assets] = 1.0 / T  # n_fail block
        self._feat_scale = feat_scale

        # --- exp5 bcn80 diagnostics (2026-10-27) ---------------------------
        # RISKX arm: training-only risk shaping. set_risk_shaping(R) adds R_i
        # (EUR) to the TRAINING cost for every epoch asset i is failed and not
        # under renovation, so leaving a failed asset alone for one epoch costs
        # at least what renovating it would. Evaluation, selection and every
        # logged cost stay in true euros. None = training_reward == shape_reward.
        cfg = self._env.config
        self.risk_shaping: np.ndarray | None = None
        self._d_fail = float(cfg.d_fail)
        # DECOMP arm (critic_mode='asset'): maintenance and risk are separable
        # per asset, travel is not. Per-asset critic V_i(local state of i, t,
        # static features of i, embedding of i) on the asset's own maintenance
        # + risk, the full-state critic re-used as the travel head; per-head
        # GAE; asset i's PPO ratio is weighed by A_i = A_i^own + A^travel.
        # Rewards are linear (-component / comp_cost_scale): a log transform of
        # the total cost does not decompose.
        self.critic_mode = critic_mode
        self.travel_transform = travel_transform          # PADC_TSYM arm, see cost_components
        self.travel_symlog_scale = float(travel_symlog_scale)
        self.asset_critic = None
        if critic_mode == 'asset':
            import torch.nn as nn
            self.comp_cost_scale = float(np.mean(cfg.c_ren))
            static = np.stack([cfg.c_ren, cfg.asset_lengths_m, 1.0 / np.asarray(cfg.mu_h),
                               cfg.risk_rate()], axis=1).astype(np.float64)
            self._asset_static = torch.tensor(static / static.mean(axis=0), dtype=torch.float32)
            self._asset_emb_dim = 8
            self.asset_critic = nn.ModuleDict({
                'emb': nn.Embedding(n_assets, self._asset_emb_dim),
                'mlp': nn.Sequential(
                    nn.Linear(5 + 1 + static.shape[1] + self._asset_emb_dim, hidden_dims[0]),
                    nn.ReLU(),
                    nn.Linear(hidden_dims[0], hidden_dims[-1]), nn.ReLU(),
                    nn.Linear(hidden_dims[-1], 1)),
            }).float()
            self._asset_critic_opt = torch.optim.Adam(self.asset_critic.parameters(), lr=critic_lr)
            self._comp_rms = _RunningMeanStdVec(n_assets + 1)

    # ------------------------------------------------------------------
    # State → tensor
    # ------------------------------------------------------------------

    def _state_to_tensor(self, state: State) -> 'torch.Tensor':
        """Convert state to (1, input_dim) float tensor."""
        import torch
        feat = state.features().astype(np.float32)
        if self.finite_horizon:
            T = self._env.config.T
            t_norm = np.array([state.t / T], dtype=np.float32)
            feat = np.concatenate([feat, t_norm])
        feat = feat * self._feat_scale  # rescale n_fail block to ~O(1)
        return torch.tensor(feat).unsqueeze(0)

    def _value_raw(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """Critic value in RAW (euro) units. The critic head outputs a
        standardized value; we invert the return normalization here so that
        everything GAE consumes stays in raw reward units."""
        return self.critic.forward(x) * self._ret_rms.std + self._ret_rms.mean

    def predict_value(self, state: State) -> float:
        """Raw-unit value estimate for a single state (used for GAE bootstrap).
        DECOMP arm: the sum of the asset heads and the travel head."""
        import torch
        with torch.no_grad():
            x = self._state_to_tensor(state)
            if self.critic_mode == 'asset':
                return float(self._heads_raw(x).sum().item())
            return float(self._value_raw(x).item())

    # ------------------------------------------------------------------
    # exp4-collapse helpers: pair mask, reward transform, actor-agnostic logits
    # ------------------------------------------------------------------

    def action_mask(self, state: State) -> np.ndarray:
        """(N, 4) feasibility mask for `state`: the env's per-asset mask, plus
        (pair_mask) renovation blocked for every asset whose zone-splitting
        partner is already under renovation."""
        mask = self._env.feasible_actions(state)
        if self.pair_mask and self.pair_members.size:
            blocked = self.pair_partner[:, state.h > 0].any(axis=1)
            if blocked.any():
                mask = mask.copy()
                mask[blocked, self._env.ACTION_RENOVATE] = False
        return mask

    def _block_partners(self, mask: np.ndarray, i: int, undecided: np.ndarray) -> None:
        """Asset i starts a renovation: forbid action 2 for its not-yet-decided partners."""
        js = np.flatnonzero(self.pair_partner[i] & undecided)
        if js.size:
            mask[js, self._env.ACTION_RENOVATE] = False

    def _resolve_pairs(self, logits: 'torch.Tensor', mask: np.ndarray, pick) -> tuple:
        """Sequential pair resolution for the factorised actor (MASK arm).

        All assets are picked jointly first (one draw per asset, as in the
        default path); the pair members are then re-picked in index order,
        each under the current row mask, and a member that picks 2 blocks
        action 2 for its still-undecided partners. A row is only ever changed
        BEFORE its asset is (re-)picked, so the returned mask is exactly the
        mask every stored action was drawn under: `update_ppo` recomputes the
        same log-probabilities from (states, actions, masks).
        Returns (action (N,) long tensor, final mask (N, 4) bool ndarray)."""
        import torch
        mask = mask.copy()
        logits = logits.clone()
        logits[~torch.as_tensor(mask)] = -1e9
        action = pick(logits)                                   # (N,)
        undecided = np.zeros(self.n_assets, dtype=bool)
        undecided[self.pair_members] = True
        for i in self.pair_members:
            undecided[i] = False
            row = logits[i].clone()
            row[~torch.as_tensor(mask[i])] = -1e9
            a_i = int(pick(row.unsqueeze(0))[0])
            action[i] = a_i
            if a_i == self._env.ACTION_RENOVATE:
                self._block_partners(mask, int(i), undecided)
        return action, mask

    def _guard_order(self, state: State, mask: np.ndarray) -> list:
        """Assets the zone guard visits: not under renovation, renovation feasible;
        most-degraded first, ties by index (= ZoneCutGuard.filter's admission order)."""
        R = self._env.ACTION_RENOVATE
        d = np.asarray(state.d)
        cand = np.flatnonzero((np.asarray(state.h) <= 0) & mask[:, R])
        return sorted(cand.tolist(), key=lambda j: (-float(d[j]), j))

    def _guard_resolve(self, logits: 'torch.Tensor', mask: np.ndarray, state: State,
                       pick) -> tuple:
        """Zone-cut-guarded draw for the factorised actor (PADC_GUARD arm).

        All assets are drawn jointly under `mask` first. The guard then visits the
        candidate starts in _guard_order; asset i's renovation is admissible iff the
        closed set (h > 0) plus the starts already admitted plus i does not split the
        zone set. If not admissible, action 2 is masked in row i and, when i had drawn
        it, i is re-drawn from the masked row. Re-drawing a rejected draw gives exactly
        the masked-row distribution, and row i depends only on the final actions of the
        assets visited before i, so the stored mask reproduces every action's
        log-probability in the update (a masked autoregressive factorisation).
        Returns (action (N,) long tensor, final mask (N, 4) bool ndarray)."""
        import torch
        R = self._env.ACTION_RENOVATE
        mask = mask.copy()
        logits = logits.clone()
        logits[~torch.as_tensor(mask)] = -1e9
        action = pick(logits)
        closed = set(np.flatnonzero(np.asarray(state.h) > 0).tolist())
        for i in self._guard_order(state, mask):
            if self._zguard.splits(closed | {i}):
                mask[i, R] = False
                if int(action[i]) == R:
                    row = logits[i].clone()
                    row[R] = -1e9
                    action[i] = int(pick(row.unsqueeze(0))[0])
                    self.zone_guard_blocks += 1
            elif int(action[i]) == R:
                closed.add(i)
        return action, mask

    def mask_for_action(self, state: State, action: np.ndarray) -> np.ndarray:
        """The mask the sampler would have produced for this (state, action):
        env mask (+ pair rule on the state), then, for pair members in index
        order that renovate, action 2 blocked for later partners. Used where an
        action comes from outside the sampler (Phase-0 BC, ExIt, probes).
        zone_guard: the guard's rows for this action (a guarded heuristic's action
        is always admissible; a zone-splitting start raises)."""
        mask = self.action_mask(state).copy()
        if self._zguard is not None:
            R = self._env.ACTION_RENOVATE
            closed = set(np.flatnonzero(np.asarray(state.h) > 0).tolist())
            for i in self._guard_order(state, mask):
                if self._zguard.splits(closed | {i}):
                    if int(action[i]) == R:
                        raise ValueError(f"action violates the zone guard at asset {i}")
                    mask[i, R] = False
                elif int(action[i]) == R:
                    closed.add(i)
            return mask
        if self.pair_mask and self.pair_members.size:
            undecided = np.zeros(self.n_assets, dtype=bool)
            undecided[self.pair_members] = True
            for i in self.pair_members:
                undecided[i] = False
                if int(action[i]) == self._env.ACTION_RENOVATE:
                    if not mask[i, self._env.ACTION_RENOVATE]:
                        raise ValueError(f"action violates the pair mask at asset {i}")
                    self._block_partners(mask, int(i), undecided)
        return mask

    def _logits_for(self, states: 'torch.Tensor', actions: 'torch.Tensor') -> 'torch.Tensor':
        """(B, N, 4) logits that scored `actions` in `states`: the factorised
        actors ignore `actions`; the AR actor is teacher-forced on them."""
        if self.actor_arch == 'ar':
            return self.actor.teacher_forced(states, actions)
        return self.actor.forward(states)

    def log_probs_and_entropy(self, states: 'torch.Tensor', actions: 'torch.Tensor',
                              masks: 'torch.Tensor') -> tuple:
        """Per-sample joint log-probability (B,) and entropy (B,) of `actions`
        under the current policy, masks applied as at sampling time."""
        from torch.distributions import Categorical
        logits = self._logits_for(states, actions).masked_fill(~masks, -1e9)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions).sum(dim=-1), dist.entropy().sum(dim=-1)

    # ------------------------------------------------------------------
    # ANCHOR arm: frozen best-so-far actor as a KL teacher
    # ------------------------------------------------------------------

    def set_anchor(self) -> None:
        """Freeze a copy of the CURRENT actor weights as the KL anchor."""
        import copy
        self.anchor_state = {k: v.detach().clone() for k, v in self.actor._model.state_dict().items()}
        if self._anchor_actor is None:
            self._anchor_actor = copy.deepcopy(self.actor)     # same architecture / order
        self._anchor_actor._model.load_state_dict(self.anchor_state)
        for p in self._anchor_actor._model.parameters():
            p.requires_grad_(False)
        self.anchor_refreshes += 1

    def anchor_kl(self, states: 'torch.Tensor', actions: 'torch.Tensor',
                  masks: 'torch.Tensor') -> 'torch.Tensor':
        """(B,) KL(pi_anchor || pi_theta) summed over assets, both policies under
        the stored masks (masked actions carry zero anchor mass)."""
        import torch
        import torch.nn.functional as F
        with torch.no_grad():
            if self.actor_arch == 'ar':
                la = self._anchor_actor.teacher_forced(states, actions)
            else:
                la = self._anchor_actor.forward(states)
            la = la.masked_fill(~masks, -1e9)
            pa = torch.softmax(la, dim=-1)
            logpa = F.log_softmax(la, dim=-1)
        logpt = F.log_softmax(self._logits_for(states, actions).masked_fill(~masks, -1e9), dim=-1)
        return (pa * (logpa - logpt)).sum(dim=-1).sum(dim=-1)

    def _adapt_anchor_beta(self, kl_sum_mean: float) -> None:
        """PPO-penalty rule on the summed-over-assets KL: target = kl_target * N."""
        target = self.anchor_kl_target * self.n_assets
        if kl_sum_mean > 1.5 * target:
            self.anchor_beta = min(self.anchor_beta * 2.0, 1e3)
        elif kl_sum_mean < target / 1.5:
            self.anchor_beta = max(self.anchor_beta / 2.0, 1e-3)

    def set_reward_transform(self, kind: str = 'none', cost_scale: float | None = None) -> None:
        if kind not in ('none', 'symlog'):
            raise ValueError(f"reward_transform must be 'none' or 'symlog', got {kind!r}")
        if kind == 'symlog' and not (cost_scale and cost_scale > 0):
            raise ValueError("symlog reward transform needs a positive cost_scale")
        self.reward_transform = kind
        self.reward_cost_scale = float(cost_scale) if cost_scale else None

    def shape_reward(self, cost: float) -> float:
        """Training reward for a step cost: -cost (default, literal), or
        -symlog(cost / cost_scale) in the SYMLOG arm."""
        if self.reward_transform == 'symlog':
            return -symlog(cost / self.reward_cost_scale)
        return -cost

    # ------------------------------------------------------------------
    # exp5 bcn80 diagnostics: risk shaping (RISKX) and the per-asset critic (DECOMP)
    # ------------------------------------------------------------------

    def set_risk_shaping(self, per_asset_eur: 'np.ndarray | None') -> None:
        """R_i (EUR) added to the training cost per epoch asset i is failed and not
        under renovation; None switches the shaping off."""
        if per_asset_eur is None:
            self.risk_shaping = None
            return
        r = np.asarray(per_asset_eur, dtype=np.float64)
        if r.shape != (self.n_assets,) or (r < 0).any():
            raise ValueError(f"risk shaping needs {self.n_assets} non-negative values, got {r.shape}")
        self.risk_shaping = r

    def _shaping_cost(self, state: State) -> np.ndarray:
        """(N,) training-only shaping cost of the pre-decision state (zeros if off)."""
        if self.risk_shaping is None:
            return np.zeros(self.n_assets)
        failed = (np.asarray(state.d) >= self._d_fail) & (np.asarray(state.h) == 0)
        return self.risk_shaping * failed

    def training_reward(self, state: State, action: np.ndarray, cost: float) -> float:
        """Scalar training reward of one collected step. Default (no shaping,
        joint critic): shape_reward(cost), i.e. today's reward exactly. RISKX:
        the shaping cost is added before the transform. DECOMP: the linear sum
        of the component rewards (the update uses the components themselves)."""
        if self.risk_shaping is not None:
            cost = cost + float(self._shaping_cost(state).sum())
        if self.critic_mode == 'asset':
            return -cost / self.comp_cost_scale
        return self.shape_reward(cost)

    def cost_components(self, state: State, action: np.ndarray, cost: float) -> np.ndarray:
        """(N+1,) component rewards of one step for the DECOMP critic: asset i's own
        maintenance (action cost) + risk (+ shaping) and, last, the network travel
        = the rest of the step cost. Same formulas as InfraEnv._compute_cost on
        the pre-decision state; the components sum to -cost / comp_cost_scale."""
        cfg = self._env.config
        a = np.asarray(action)
        maint = (np.asarray(cfg.c_ren) * (a == self._env.ACTION_RENOVATE)
                 + np.asarray(cfg.c_rep) * (a == self._env.ACTION_REPAIR))
        failed = (np.asarray(state.d) >= cfg.d_fail) & (np.asarray(state.h) == 0)
        risk = cfg.risk_rate() * np.asarray(state.n_fail) * cfg.asset_lengths_m * cfg.dt * failed
        own = maint + risk
        travel = float(cost) - float(own.sum())
        own = own + self._shaping_cost(state)
        if self.travel_transform == 'symlog':
            # PADC_TSYM arm (2026-11-15): s * symlog(travel / s) with s = travel_symlog_scale
            # x comp_cost_scale. ~linear below s (ordinary epochs keep their euro trade-off
            # against maintenance and risk), logarithmic above (a zone-cut epoch of ~32 B
            # becomes ~0.75 B at s ~ 138 M). The asset heads stay linear.
            s = self.travel_symlog_scale * self.comp_cost_scale
            travel = s * symlog(travel / s)
        return -np.append(own, travel) / self.comp_cost_scale

    def _heads_norm(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """(B, N+1) standardized head values: N asset heads, then travel."""
        import torch
        B, N = x.shape[0], self.n_assets
        local = x[:, :5 * N].reshape(B, 5, N).transpose(1, 2)            # (B, N, 5)
        if self.finite_horizon:
            t = x[:, 5 * N:5 * N + 1].unsqueeze(1).expand(B, N, 1)
        else:
            t = torch.zeros(B, N, 1)
        static = self._asset_static.unsqueeze(0).expand(B, N, -1)
        emb = self.asset_critic['emb'].weight.unsqueeze(0).expand(B, N, -1)
        v_assets = self.asset_critic['mlp'](torch.cat([local, t, static, emb], dim=-1)).squeeze(-1)
        return torch.cat([v_assets, self.critic.forward(x).unsqueeze(-1)], dim=-1)

    def _heads_raw(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """(B, N+1) head values in reward units (component rewards)."""
        import torch
        mean = torch.as_tensor(self._comp_rms.mean, dtype=torch.float32)
        std = torch.as_tensor(self._comp_rms.std, dtype=torch.float32)
        return self._heads_norm(x) * std + mean

    def finish_rollout(self, buf: RolloutBuffer, gamma: float) -> None:
        """End of a collected episode: GAE. Default = buf.compute_gae(0.0, ...),
        today's path. DECOMP: per-head values of the episode's states (the critic
        is the collection-time critic), per-head GAE, A_i = A_i^own + A^travel;
        buf.values / _advantages / _returns hold the joint sums for diagnostics."""
        if self.critic_mode != 'asset':
            buf.compute_gae(0.0, gamma, self.gae_lambda)
            return
        import torch
        R = np.stack(buf.comp_rewards).astype(np.float64)                  # (T, N+1)
        with torch.no_grad():
            V = self._heads_raw(torch.tensor(np.stack(buf.states).astype(np.float32))).numpy()
        V = V.astype(np.float64)
        T = R.shape[0]
        adv = np.zeros_like(R)
        gae = np.zeros(R.shape[1])
        for t in reversed(range(T)):
            v_next = V[t + 1] if t < T - 1 else 0.0
            gae = R[t] + gamma * v_next - V[t] + gamma * self.gae_lambda * gae
            adv[t] = gae
        ret = adv + V
        buf._adv_mat = (adv[:, :-1] + adv[:, -1:]).astype(np.float32)        # (T, N)
        buf._ret_mat = ret.astype(np.float32)                                # (T, N+1)
        buf.values = list(V.sum(axis=1))
        buf._advantages = adv.sum(axis=1).astype(np.float32)
        buf._returns = ret.sum(axis=1).astype(np.float32)

    def _update_return_stats(self, returns: np.ndarray) -> None:
        """Update the return statistics once per rollout. PopArt: rescale the
        critic head so raw-unit predictions are unchanged by the shift
        (W <- W*s0/s1, b <- (s0*b + m0 - m1)/s1). The head is fetched here, not
        cached, because curriculum_reset_critic rebuilds critic._model."""
        if returns is None:
            return
        if self.value_norm != 'popart':
            self._ret_rms.update(returns)
            return
        import torch
        m0, s0 = self._ret_rms.mean, self._ret_rms.std
        self._ret_rms.update(returns)
        m1, s1 = self._ret_rms.mean, self._ret_rms.std
        head = self.critic._model[-1]
        with torch.no_grad():
            head.weight.mul_(s0 / s1)
            head.bias.copy_((s0 * head.bias + (m0 - m1)) / s1)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def act(self, state: State) -> np.ndarray:
        """Greedy (argmax) action for evaluation."""
        import torch
        with torch.no_grad():
            x = self._state_to_tensor(state)
            if self.actor_arch == 'ar':
                action, _lp, _m = self.actor.decode(
                    x, self.action_mask(state), lambda d: d.probs.argmax(dim=-1),
                    partner=self.pair_partner if self.pair_mask else None)
                return action.numpy()
            if self.actor_arch == 'per_asset_coord':
                _code, executed, _lp, _m = self.actor.act(x, self.action_mask(state), greedy=True,
                                                          resolve=self._coord_resolver(state))
                return executed
            logits = self.actor.forward(x)[0]          # (N, 4)
            if self._zguard is not None:
                action, _m = self._guard_resolve(logits, self.action_mask(state), state,
                                                 lambda lg: lg.argmax(dim=-1))
                return action.numpy()
            if self.pair_mask and self.pair_members.size:
                action, _m = self._resolve_pairs(logits, self.action_mask(state),
                                                 lambda lg: lg.argmax(dim=-1))
                return action.numpy()
            mask = self._env.feasible_actions(state)    # (N, 4) bool
            logits[~mask] = -1e9
            action = logits.argmax(dim=-1)
        return action.numpy()

    def act_with_info(
        self, state: State, mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Stochastic action + log-prob sum + value estimate + the (N, 4) mask
        the action was drawn under, for rollout collection. The default path
        (factorised actor, no pair mask, no mask given) draws exactly as before.
        `mask` (Go-Explore restarts, training/goexplore.py): draw under this
        caller-supplied feasibility mask instead of the agent's own."""
        import torch
        from torch.distributions import Categorical
        with torch.no_grad():
            x = self._state_to_tensor(state)
            if self.actor_arch == 'ar':
                value = self._value_raw(x).item()
                action, log_prob, mask = self.actor.decode(
                    x, self.action_mask(state) if mask is None else np.asarray(mask, bool),
                    lambda d: d.sample(),
                    partner=self.pair_partner if self.pair_mask else None)
                return action.numpy(), float(log_prob), value, mask
            if self.actor_arch == 'per_asset_coord':
                # returns the stored CODE (proposal + 4 * keep); the collector
                # runs executed_action(code) in the env
                if mask is not None:
                    raise NotImplementedError("caller-supplied masks are not supported by "
                                              "actor_arch='per_asset_coord'")
                code, _executed, log_prob, mask = self.actor.act(
                    x, self.action_mask(state), greedy=False, resolve=self._coord_resolver(state))
                return code, log_prob, self._value_raw(x).item(), mask
            logits = self.actor.forward(x)[0]           # (N, 4)
            value = self._value_raw(x).item()           # scalar, raw euro units
            if self._zguard is not None:
                if mask is not None:
                    raise NotImplementedError("caller-supplied masks are not combined with zone_guard")
                action, mask = self._guard_resolve(
                    logits, self.action_mask(state), state,
                    lambda lg: Categorical(logits=lg).sample())
                lp, _ent = self.log_probs_and_entropy(
                    x, action.unsqueeze(0), torch.as_tensor(mask).unsqueeze(0))
                return action.numpy(), float(lp[0]), value, mask
            if mask is not None:
                mask = np.asarray(mask, dtype=bool).copy()
                logits[~torch.as_tensor(mask)] = -1e9
                dist = Categorical(logits=logits)
                action = dist.sample()
                return action.numpy(), dist.log_prob(action).sum().item(), value, mask
            if self.pair_mask and self.pair_members.size:
                action, mask = self._resolve_pairs(
                    logits, self.action_mask(state),
                    lambda lg: Categorical(logits=lg).sample())
                lp, _ent = self.log_probs_and_entropy(
                    x, action.unsqueeze(0), torch.as_tensor(mask).unsqueeze(0))
                return action.numpy(), float(lp[0]), value, mask
            mask = self._env.feasible_actions(state)    # (N, 4) bool
            logits[~mask] = -1e9
            dist = Categorical(logits=logits)           # N independent
            action = dist.sample()                      # (N,)
            log_prob = dist.log_prob(action).sum()      # scalar
        return action.numpy(), log_prob.item(), value, mask

    def _coord_resolver(self, state: State):
        """The zone guard for the coordination actor's proposal stage (None when off)."""
        if self._zguard is None:
            return None
        return lambda logits, mask, pick: self._guard_resolve(logits, mask, state, pick)

    def executed_action(self, action: np.ndarray) -> np.ndarray:
        """The env action of an act_with_info() action: the action itself, except
        for the coordination actor, whose stored action is a code."""
        if self.actor_arch == 'per_asset_coord':
            return self.actor.executed(action)
        return action

    def _asset_log_probs(self, S: 'torch.Tensor', A: 'torch.Tensor',
                         M: 'torch.Tensor') -> tuple:
        """Per-asset (log-prob, entropy), both (B, N), of stored actions."""
        from torch.distributions import Categorical
        if self.actor_arch == 'per_asset_coord':
            return self.actor.asset_log_probs(S, A, M)
        dist = Categorical(logits=self._logits_for(S, A).masked_fill(~M, -1e9))
        return dist.log_prob(A), dist.entropy()

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def update_ppo(self, rollout: RolloutBuffer) -> dict:
        """Run ppo_epochs mini-batch passes and return mean loss stats."""
        if self.critic_mode == 'asset':
            return self._update_ppo_asset(rollout)
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Categorical

        total_l_clip = 0.0
        total_l_value = 0.0
        total_entropy = 0.0
        total_anchor_kl = 0.0
        n_updates = 0
        use_anchor = self.anchor_state is not None
        if use_anchor and self.actor_arch == 'per_asset_coord':
            raise NotImplementedError("the ANCHOR penalty is not combined with actor_arch='per_asset_coord'")

        # Update running return stats once per rollout, then train the critic to
        # predict STANDARDIZED returns (O(1) targets). Stats are frozen for the
        # duration of this update so the critic head and the (already-collected)
        # raw value estimates remain mutually consistent.
        self._update_return_stats(rollout._returns)
        ret_mean, ret_std = self._ret_rms.mean, self._ret_rms.std

        # Critic fit diagnostic: explained variance of the collection-time value
        # predictions vs the realized GAE returns (raw euro units). ~1 = the
        # critic tracks returns; ~0 = it predicts a constant; <0 = worse than a
        # constant. Logged per update alongside the losses.
        _vals = np.asarray(rollout.values, dtype=np.float64)
        _rets = np.asarray(rollout._returns, dtype=np.float64)
        critic_ev = float(1.0 - np.var(_rets - _vals) / (np.var(_rets) + 1e-12))

        for _ in range(self.ppo_epochs):
            for batch in rollout.mini_batches(self.mini_batch_size):
                if self.actor_arch == 'per_asset_coord':
                    # stored actions are codes (proposal + 4 * keep): score them with the
                    # coordination actor, summed over assets as at collection time
                    lp_a, ent_a = self._asset_log_probs(batch.states, batch.actions, batch.masks)
                    new_log_probs = lp_a.sum(dim=-1)                          # (B,)
                    entropy = ent_a.sum(dim=-1).mean()                        # scalar
                else:
                    logits = self._logits_for(batch.states, batch.actions)   # (B, N, 4)
                    logits = logits.masked_fill(~batch.masks, -1e9)

                    dist = Categorical(logits=logits)
                    new_log_probs = dist.log_prob(batch.actions).sum(dim=-1)  # (B,)
                    entropy = dist.entropy().sum(dim=-1).mean()               # scalar

                ratio = (new_log_probs - batch.old_log_probs).exp()
                adv = batch.advantages
                l_clip = torch.min(
                    ratio * adv,
                    ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv,
                ).mean()

                # Critic predicts standardized values; compare to standardized
                # returns so the regression target is O(1) (see __init__ note).
                values = self.critic.forward(batch.states)  # (B,) normalized
                ret_target = (batch.returns - ret_mean) / ret_std
                l_value = F.mse_loss(values, ret_target)

                loss = -l_clip + self.value_coef * l_value - self.entropy_coef * entropy
                if use_anchor:
                    kl_anchor = self.anchor_kl(batch.states, batch.actions, batch.masks).mean()
                    loss = loss + self.anchor_beta * kl_anchor
                    total_anchor_kl += kl_anchor.item()

                self.actor._optimizer.zero_grad()
                self._critic_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor._model.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic._model.parameters(), 0.5)
                self.actor._optimizer.step()
                self._critic_opt.step()

                total_l_clip += l_clip.item()
                total_l_value += l_value.item()
                total_entropy += entropy.item()
                n_updates += 1

        denom = max(n_updates, 1)
        out = {
            'l_clip': total_l_clip / denom,
            'l_value': total_l_value / denom,
            'entropy': total_entropy / denom,
            'critic_ev': critic_ev,
        }
        if use_anchor:
            kl_mean = total_anchor_kl / denom                   # summed over assets
            self._adapt_anchor_beta(kl_mean)
            out['anchor_kl'] = kl_mean / max(self.n_assets, 1)  # per asset, nats
            out['anchor_beta'] = self.anchor_beta
        return out

    def _update_ppo_asset(self, rollout: RolloutBuffer) -> dict:
        """DECOMP update: per-asset clipped surrogate with per-asset advantages
        A_i = A_i^own + A^travel (summed over assets), per-head standardized value
        regression (N asset heads + travel). The per-asset old log-probs are
        recomputed from the collection policy, which has not changed since the
        rollout was collected. Advantages are normalized over the entries whose
        asset had a choice (more than one feasible action)."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Categorical
        if self.anchor_state is not None:
            raise NotImplementedError("the ANCHOR penalty is not combined with critic_mode='asset'")
        if rollout._adv_mat is None:
            raise ValueError("critic_mode='asset' needs finish_rollout() per episode first")

        self._comp_rms.update(rollout._ret_mat)
        ret_mean = torch.as_tensor(self._comp_rms.mean, dtype=torch.float32)
        ret_std = torch.as_tensor(self._comp_rms.std, dtype=torch.float32)
        _vals = np.asarray(rollout.values, dtype=np.float64)
        _rets = np.asarray(rollout._returns, dtype=np.float64)
        critic_ev = float(1.0 - np.var(_rets - _vals) / (np.var(_rets) + 1e-12))

        S = torch.tensor(np.stack(rollout.states).astype(np.float32))
        A = torch.tensor(np.stack(rollout.actions), dtype=torch.long)
        M = torch.tensor(np.stack(rollout.masks))
        free = M.sum(dim=-1) > 1                                          # (T, N)
        adv = torch.tensor(rollout._adv_mat)
        sel = adv[free] if bool(free.any()) else adv.flatten()
        adv = (adv - sel.mean()) / (sel.std() + 1e-8)
        ret_target = (torch.tensor(rollout._ret_mat) - ret_mean) / ret_std
        with torch.no_grad():
            old_lp, _ = self._asset_log_probs(S, A, M)

        tot = {'l_clip': 0.0, 'l_value': 0.0, 'entropy': 0.0}
        n_updates = 0
        T = S.shape[0]
        for _ in range(self.ppo_epochs):
            perm = np.random.permutation(T)
            for lo in range(0, T, self.mini_batch_size):
                b = torch.as_tensor(perm[lo:lo + self.mini_batch_size])
                lp, ent = self._asset_log_probs(S[b], A[b], M[b])         # (B, N)
                entropy = ent.sum(dim=-1).mean()
                ratio = (lp - old_lp[b]).exp()
                a_b = adv[b]
                l_clip = torch.min(
                    ratio * a_b,
                    ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * a_b,
                ).sum(dim=-1).mean()
                l_value = F.mse_loss(self._heads_norm(S[b]), ret_target[b])
                loss = -l_clip + self.value_coef * l_value - self.entropy_coef * entropy

                self.actor._optimizer.zero_grad()
                self._critic_opt.zero_grad()
                self._asset_critic_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor._model.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic._model.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.asset_critic.parameters(), 0.5)
                self.actor._optimizer.step()
                self._critic_opt.step()
                self._asset_critic_opt.step()

                tot['l_clip'] += l_clip.item()
                tot['l_value'] += l_value.item()
                tot['entropy'] += entropy.item()
                n_updates += 1

        denom = max(n_updates, 1)
        out = {k: v / denom for k, v in tot.items()}
        out['critic_ev'] = critic_ev
        return out

    def update_bc(self, rollout: RolloutBuffer) -> dict:
        """Phase-0 warm start: **behavioral cloning** actor + normal critic regression.

        Actor: per-asset cross-entropy toward the (deterministic) heuristic action — a direct,
        one-hot imitation target, unlike ``update_ppo``'s advantage-weighted nudge. Critic: the
        same standardized-return MSE as ``update_ppo`` (so the critic is warm-started on the
        heuristic's returns under the curriculum env's cost). A small entropy bonus keeps the
        cloned policy from collapsing to fully deterministic (which would starve Phase-1
        exploration). Warms **both** heads. No ratios / advantages are used."""
        if self.critic_mode == 'asset':
            return self._update_bc_asset(rollout)
        if self.actor_arch == 'per_asset_coord':
            raise NotImplementedError("Phase-0 BC is not implemented for actor_arch='per_asset_coord'")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Categorical

        total_bc = 0.0
        total_l_value = 0.0
        total_entropy = 0.0
        n_updates = 0

        # Critic target normalization: identical to update_ppo (frozen for this update).
        self._update_return_stats(rollout._returns)
        ret_mean, ret_std = self._ret_rms.mean, self._ret_rms.std

        # Critic fit diagnostic: explained variance of the collection-time value
        # predictions vs the realized GAE returns (raw euro units). ~1 = the
        # critic tracks returns; ~0 = it predicts a constant; <0 = worse than a
        # constant. Logged per update alongside the losses.
        _vals = np.asarray(rollout.values, dtype=np.float64)
        _rets = np.asarray(rollout._returns, dtype=np.float64)
        critic_ev = float(1.0 - np.var(_rets - _vals) / (np.var(_rets) + 1e-12))

        for _ in range(self.ppo_epochs):
            for batch in rollout.mini_batches(self.mini_batch_size):
                logits = self._logits_for(batch.states, batch.actions)   # (B, N, 4)
                logits = logits.masked_fill(~batch.masks, -1e9)

                # Actor BC: -log pi(a_heuristic | s), summed over assets, averaged over batch.
                log_probs = F.log_softmax(logits, dim=-1)   # (B, N, 4)
                chosen = log_probs.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)  # (B, N)
                l_bc = -chosen.sum(dim=-1).mean()

                dist = Categorical(logits=logits)
                entropy = dist.entropy().sum(dim=-1).mean()

                # Critic: standardized-return regression (same as update_ppo).
                values = self.critic.forward(batch.states)  # (B,) normalized
                ret_target = (batch.returns - ret_mean) / ret_std
                l_value = F.mse_loss(values, ret_target)

                loss = l_bc + self.value_coef * l_value - self.entropy_coef * entropy

                self.actor._optimizer.zero_grad()
                self._critic_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor._model.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic._model.parameters(), 0.5)
                self.actor._optimizer.step()
                self._critic_opt.step()

                total_bc += l_bc.item()
                total_l_value += l_value.item()
                total_entropy += entropy.item()
                n_updates += 1

        denom = max(n_updates, 1)
        return {
            'l_bc': total_bc / denom,
            'l_value': total_l_value / denom,
            'entropy': total_entropy / denom,
            'critic_ev': critic_ev,
        }

    def _update_bc_asset(self, rollout: RolloutBuffer) -> dict:
        """PADC_WS arm (2026-11-15): Phase-0 behavioural cloning for critic_mode='asset'.

        Actor: the same per-asset cross-entropy toward the heuristic action as update_bc.
        Critic: the per-head standardized-return regression of _update_ppo_asset (N asset
        heads + travel head) on the heuristic's per-head returns, so PPO starts with heads
        fitted on a policy that renovates failed assets. The coordination actor stores a
        code, not an env action, so it has no cloning target here."""
        if self.actor_arch == 'per_asset_coord':
            raise NotImplementedError("Phase-0 BC is not implemented for actor_arch='per_asset_coord'")
        if rollout._ret_mat is None:
            raise ValueError("critic_mode='asset' needs finish_rollout() per episode first")
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Categorical

        self._comp_rms.update(rollout._ret_mat)
        ret_mean = torch.as_tensor(self._comp_rms.mean, dtype=torch.float32)
        ret_std = torch.as_tensor(self._comp_rms.std, dtype=torch.float32)
        _vals = np.asarray(rollout.values, dtype=np.float64)
        _rets = np.asarray(rollout._returns, dtype=np.float64)
        critic_ev = float(1.0 - np.var(_rets - _vals) / (np.var(_rets) + 1e-12))

        S = torch.tensor(np.stack(rollout.states).astype(np.float32))
        A = torch.tensor(np.stack(rollout.actions), dtype=torch.long)
        M = torch.tensor(np.stack(rollout.masks))
        ret_target = (torch.tensor(rollout._ret_mat) - ret_mean) / ret_std

        tot = {'l_bc': 0.0, 'l_value': 0.0, 'entropy': 0.0}
        n_updates = 0
        T = S.shape[0]
        for _ in range(self.ppo_epochs):
            perm = np.random.permutation(T)
            for lo in range(0, T, self.mini_batch_size):
                b = torch.as_tensor(perm[lo:lo + self.mini_batch_size])
                logits = self._logits_for(S[b], A[b]).masked_fill(~M[b], -1e9)
                chosen = F.log_softmax(logits, dim=-1).gather(-1, A[b].unsqueeze(-1)).squeeze(-1)
                l_bc = -chosen.sum(dim=-1).mean()
                entropy = Categorical(logits=logits).entropy().sum(dim=-1).mean()
                l_value = F.mse_loss(self._heads_norm(S[b]), ret_target[b])
                loss = l_bc + self.value_coef * l_value - self.entropy_coef * entropy

                self.actor._optimizer.zero_grad()
                self._critic_opt.zero_grad()
                self._asset_critic_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor._model.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.critic._model.parameters(), 0.5)
                nn.utils.clip_grad_norm_(self.asset_critic.parameters(), 0.5)
                self.actor._optimizer.step()
                self._critic_opt.step()
                self._asset_critic_opt.step()

                tot['l_bc'] += l_bc.item()
                tot['l_value'] += l_value.item()
                tot['entropy'] += entropy.item()
                n_updates += 1
        out = {k: v / max(n_updates, 1) for k, v in tot.items()}
        out['critic_ev'] = critic_ev
        return out

    def evaluate_action(
        self, state: State, action: np.ndarray, mask: np.ndarray
    ) -> tuple[float, float]:
        """
        Compute log_prob and value for an externally supplied action.
        Used in Phase 0 to train on heuristic trajectories.

        mask: (N, 4) bool — agent.mask_for_action(state, action) (equals
              env.feasible_actions(state) unless the pair mask is on)
        Returns (log_prob, value) — scalars.
        """
        import torch
        from torch.distributions import Categorical
        with torch.no_grad():
            x = self._state_to_tensor(state)             # (1, input_dim)
            action_t = torch.tensor(action, dtype=torch.long)
            logits = self._logits_for(x, action_t.unsqueeze(0))[0]   # (N, 4)
            logits_masked = logits.clone()
            logits_masked[~torch.tensor(mask)] = -1e9
            dist = Categorical(logits=logits_masked)
            log_prob = dist.log_prob(action_t).sum().item()
            value = self._value_raw(x).item()
        return log_prob, value

    # ------------------------------------------------------------------
    # Agent ABC
    # ------------------------------------------------------------------

    def update(self, transitions: list) -> None:
        """No-op — PPOTrainer calls update_ppo directly."""

    def bc_fit(self, states: list[State], actions: np.ndarray,
               epochs: int = 30, entropy_coef: float = 1e-3,
               batch_size: int = 256) -> dict:
        """Behavioral-cloning fine-tune of the ACTOR on an (s, a*) dataset.

        The ExIt apprentice step (training/exit_trainer.py): per-asset
        cross-entropy toward the expert joint actions, small entropy bonus,
        feasibility-masked logits. Unlike `update_bc` this takes a bare
        aggregate dataset (no RolloutBuffer / returns) and leaves the critic
        untouched — deployment (`act`) is actor-only, and the rollout expert
        does not consume the critic either."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.distributions import Categorical

        X = torch.cat([self._state_to_tensor(s) for s in states])       # (n, F)
        A = torch.tensor(np.asarray(actions, dtype=np.int64))           # (n, N)
        M = torch.tensor(np.stack([self.mask_for_action(s, a)
                                   for s, a in zip(states, np.asarray(actions))]))

        n = len(states)
        total_bc = total_ent = 0.0
        n_upd = 0
        g = torch.Generator().manual_seed(0)            # deterministic batching
        self.actor._model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            for lo in range(0, n, batch_size):
                idx = perm[lo:lo + batch_size]
                logits = self._logits_for(X[idx], A[idx]).masked_fill(~M[idx], -1e9)
                log_probs = F.log_softmax(logits, dim=-1)
                chosen = log_probs.gather(-1, A[idx].unsqueeze(-1)).squeeze(-1)
                l_bc = -chosen.sum(dim=-1).mean()
                entropy = Categorical(logits=logits).entropy().sum(dim=-1).mean()
                loss = l_bc - entropy_coef * entropy
                self.actor._optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor._model.parameters(), 0.5)
                self.actor._optimizer.step()
                total_bc += l_bc.item()
                total_ent += entropy.item()
                n_upd += 1
        self.actor._model.eval()
        with torch.no_grad():
            logits = self._logits_for(X, A).masked_fill(~M, -1e9)
            match = (logits.argmax(dim=-1) == A).float()
        return {'bc_loss': total_bc / max(n_upd, 1),
                'bc_entropy': total_ent / max(n_upd, 1),
                'bc_train_acc': float(match.mean()),
                'bc_train_acc_acting': float(match[A > 0].mean()) if (A > 0).any() else float('nan')}

    def save(self, path: str) -> None:
        import os, torch
        os.makedirs(path, exist_ok=True)
        torch.save(self.actor._model.state_dict(), os.path.join(path, 'ppo_actor.pt'))
        torch.save(self.critic._model.state_dict(), os.path.join(path, 'ppo_critic.pt'))
        # Return-normalization stats: needed to interpret the critic's
        # standardized output in raw units (e.g. for analysis / warm restart).
        norm = {'ret_mean': self._ret_rms.mean, 'ret_var': self._ret_rms.var,
                'ret_count': getattr(self._ret_rms, 'count', 0.0),
                'norm_kind': self.value_norm}
        if self.value_norm == 'popart':
            norm.update({'beta': self._ret_rms.beta, 'n_updates': self._ret_rms.n_updates,
                         'm1': self._ret_rms.m1, 'm2': self._ret_rms.m2})
        if self.actor_arch == 'ar':
            # The decision order is part of the policy (posthoc shells rebuild
            # the agent with a null TAP and would tie-break the order differently).
            norm['actor_arch'] = 'ar'
            norm['ar_order'] = [int(k) for k in self.actor.order]
        torch.save(norm, os.path.join(path, 'ppo_norm.pt'))
        if self.critic_mode == 'asset':
            torch.save({'state_dict': self.asset_critic.state_dict(),
                        'comp_mean': self._comp_rms.mean, 'comp_var': self._comp_rms.var,
                        'comp_count': self._comp_rms.count},
                       os.path.join(path, 'ppo_asset_critic.pt'))
        # Optimizer moments (2026-11-12): a continuation run resumes training without an
        # Adam restart. load() ignores this file; load_optimizers() reads it.
        torch.save(self._optimizer_states(), os.path.join(path, 'ppo_optim.pt'))

    def _optimizer_states(self) -> dict:
        opt = getattr(self.actor, '_optimizer', None)
        return {'actor': opt.state_dict() if opt is not None else None,
                'critic': self._critic_opt.state_dict(),
                'asset_critic': (self._asset_critic_opt.state_dict()
                                 if self.critic_mode == 'asset' else None)}

    def load_optimizers(self, path: str) -> bool:
        """Restore the Adam states written by save() (ppo_optim.pt). Returns False when
        the file is absent (agents saved before 2026-11-12), leaving fresh optimizers."""
        import os
        import torch
        p = os.path.join(path, 'ppo_optim.pt')
        if not os.path.exists(p):
            return False
        d = torch.load(p, weights_only=False)
        if d.get('actor') is not None and getattr(self.actor, '_optimizer', None) is not None:
            self.actor._optimizer.load_state_dict(d['actor'])
        self._critic_opt.load_state_dict(d['critic'])
        if self.critic_mode == 'asset' and d.get('asset_critic') is not None:
            self._asset_critic_opt.load_state_dict(d['asset_critic'])
        return True

    def load(self, path: str) -> None:
        """Restore actor/critic weights + return-normalization stats from save().
        The agent must be constructed with the SAME architecture params
        (input_dim/hidden_dims/actor_arch) — the 'pretrained' agent spec
        guarantees this by rebuilding from the original config's agent block."""
        import os
        import torch
        self.actor._model.load_state_dict(
            torch.load(os.path.join(path, 'ppo_actor.pt'), weights_only=True))
        self.critic._model.load_state_dict(
            torch.load(os.path.join(path, 'ppo_critic.pt'), weights_only=True))
        norm_p = os.path.join(path, 'ppo_norm.pt')
        if os.path.exists(norm_p):
            d = torch.load(norm_p, weights_only=False)
            self._ret_rms.mean = d['ret_mean']
            self._ret_rms.var = d['ret_var']
            if self.value_norm == 'popart':
                if d.get('norm_kind') == 'popart':
                    self._ret_rms.beta = float(d.get('beta', self._ret_rms.beta))
                    self._ret_rms.n_updates = int(d.get('n_updates', 0))
                    self._ret_rms.m1 = float(d.get('m1', d['ret_mean']))
                    self._ret_rms.m2 = float(d.get('m2', d['ret_var'] + d['ret_mean'] ** 2))
                else:                           # Welford file into a PopArt agent
                    self._ret_rms.n_updates = 1
                    self._ret_rms.m1 = float(d['ret_mean']) * self._ret_rms.beta
                    self._ret_rms.m2 = float(d['ret_var'] + d['ret_mean'] ** 2) * self._ret_rms.beta
            else:
                self._ret_rms.count = float(d.get('ret_count', 1e-4)) or 1e-4
            if self.actor_arch == 'ar' and d.get('ar_order') is not None:
                self.actor.set_order(np.asarray(d['ar_order'], dtype=int))
        ac_p = os.path.join(path, 'ppo_asset_critic.pt')
        if self.critic_mode == 'asset' and os.path.exists(ac_p):
            d = torch.load(ac_p, weights_only=False)
            self.asset_critic.load_state_dict(d['state_dict'])
            self._comp_rms.mean = np.asarray(d['comp_mean'])
            self._comp_rms.var = np.asarray(d['comp_var'])
            self._comp_rms.count = float(d['comp_count'])
