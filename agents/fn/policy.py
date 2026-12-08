"""Policy network and policy classes."""
from __future__ import annotations

import pickle
import numpy as np

from env.mdp import State, EnvConfig


# ---------------------------------------------------------------------------
# PolicyNetwork
# ---------------------------------------------------------------------------

class PolicyNetwork:
    """
    MLP in torch: input → hidden → hidden → (N × 4) logits.
    """

    def __init__(
        self,
        input_dim: int,
        n_assets: int,
        n_actions: int = 4,
        hidden_dims: list[int] | None = None,
        lr: float = 1e-3,
        T: int | None = None,
        finite_horizon: bool = True,
    ):
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.input_dim = input_dim
        self.n_assets = n_assets
        self.n_actions = n_actions
        self.hidden_dims = hidden_dims
        self.lr = lr
        # T / finite_horizon drive input normalization (see build_policy_input).
        # PPO constructs PolicyNetwork without them and normalizes its inputs
        # itself (PPOAgent._state_to_tensor), so it never calls sample_action /
        # build_policy_input — leaving T=None there is fine.
        self.T = T
        self.finite_horizon = finite_horizon
        self._model = None
        self._optimizer = None
        self._build()

    def _build(self) -> None:
        import torch
        import torch.nn as nn

        layers = []
        in_dim = self.input_dim
        for h in self.hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, self.n_assets * self.n_actions))
        self._model = nn.Sequential(*layers).float()
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """x: (batch, input_dim) → (batch, N, 4) logits."""
        import torch
        out = self._model(x)  # (batch, N*4)
        return out.view(-1, self.n_assets, self.n_actions)

    def sample_action(self, state: State) -> np.ndarray:
        """Sample action from policy network using softmax."""
        import torch
        feat = build_policy_input(state, self.n_assets, self.T, self.finite_horizon)
        x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.forward(x)  # (1, N, 4)
            probs = torch.softmax(logits, dim=-1)  # (1, N, 4)
            # Sample from categorical
            actions = torch.multinomial(
                probs.squeeze(0),  # (N, 4)
                num_samples=1
            ).squeeze(-1)  # (N,)
        return actions.numpy()


class PerAssetPolicyNetwork:
    """Per-asset shared-weights actor — the codebase's OTHER policy
    architecture (the `_asset_features`/NNPolicy pattern used by actor-critic
    and the DCL classifiers), wired for PPO.

    Drop-in for PolicyNetwork in PPOAgent (same `.forward(x) -> (B, N, 4)`,
    `._model`, `._optimizer` surface). The flat (B, 5N[+1]) input is reshaped
    INSIDE forward into per-asset observations
        [d_i, h_i, ell_i, r_i, n_fail_i, idx_i, mean_d, mean_n_fail, t_norm]
    (the 9-feature spec of CLAUDE.md §3) and ONE shared MLP maps each to its 4
    logits. Consequences vs the flat MLP: parameters are O(hidden²) instead of
    O(N·hidden) (~asset-count-independent), assets share experience (a pattern
    learned on one asset transfers to all), and the global state enters only
    through the pooled context features — an inductive bias, not full joint
    observability.

    Asset identity (`asset_id`, 2026-11-03): 'index' (default) = the scalar i/N
    in the 9 features, as before; 'onehot' appends a one-hot of i (one-hot into
    the first layer = a free per-asset bias of the first hidden layer); 'static'
    appends the asset's static features `asset_static` (N, K) and a learned
    8-dim embedding of i (the DECOMP critic's identity encoding). The 'index'
    path keeps its nn.Sequential `_model` (old checkpoints load unchanged).
    """

    EMB_DIM = 8

    def __init__(
        self,
        input_dim: int,
        n_assets: int,
        n_actions: int = 4,
        hidden_dims: list[int] | None = None,
        lr: float = 1e-3,
        asset_id: str = 'index',
        asset_static: 'np.ndarray | None' = None,
    ):
        import torch
        import torch.nn as nn

        if asset_id not in ('index', 'onehot', 'static'):
            raise ValueError(f"asset_id must be 'index', 'onehot' or 'static', got {asset_id!r}")
        if asset_id == 'static' and asset_static is None:
            raise ValueError("asset_id='static' needs asset_static (N, K)")
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.input_dim = input_dim
        self.n_assets = n_assets
        self.n_actions = n_actions
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.asset_id = asset_id
        # (5N + 1) input ⇒ trailing normalized-t column; 5N ⇒ stationary.
        self.finite_horizon = input_dim == 5 * n_assets + 1

        self._static = None
        n_extra = 0
        if asset_id == 'onehot':
            n_extra = n_assets
        elif asset_id == 'static':
            self._static = torch.as_tensor(np.asarray(asset_static), dtype=torch.float32)
            if self._static.shape[0] != n_assets:
                raise ValueError(f"asset_static must have {n_assets} rows, got {tuple(self._static.shape)}")
            n_extra = self._static.shape[1] + self.EMB_DIM
        self.obs_dim = 9 + n_extra                 # per-asset observation size

        layers = []
        in_dim = self.obs_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        mlp = nn.Sequential(*layers).float()
        if asset_id == 'static':
            self._model = nn.ModuleDict({'mlp': mlp,
                                         'emb': nn.Embedding(n_assets, self.EMB_DIM)}).float()
            self._mlp = self._model['mlp']
        else:
            self._model = mlp
            self._mlp = mlp
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)

        # Static per-asset index feature (normalized), shaped for broadcast.
        self._idx = torch.arange(n_assets, dtype=torch.float32).unsqueeze(0) / n_assets

    def obs(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """(B, 5N[+1]) flat state → (B, N, obs_dim) per-asset observations."""
        import torch
        B, N = x.shape[0], self.n_assets
        feats = _per_asset_feats(x, N, self.finite_horizon, self._idx)   # (B, N, 9)
        if self.asset_id == 'onehot':
            eye = torch.eye(N, dtype=feats.dtype).unsqueeze(0).expand(B, N, N)
            feats = torch.cat([feats, eye], dim=-1)
        elif self.asset_id == 'static':
            static = self._static.unsqueeze(0).expand(B, N, -1)
            emb = self._model['emb'].weight.unsqueeze(0).expand(B, N, -1)
            feats = torch.cat([feats, static, emb], dim=-1)
        return feats

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """x: (batch, 5N[+1]) flat state features → (batch, N, 4) logits."""
        B = x.shape[0]
        N = self.n_assets
        feats = self.obs(x)
        return self._mlp(feats.reshape(B * N, self.obs_dim)).view(B, N, self.n_actions)


class PerAssetCoordPolicyNetwork:
    """Per-asset actor with an explicit coordination step (PADC_CO arm, 2026-11-03).

    Stage 1 (proposal): the shared per-asset actor (PerAssetPolicyNetwork,
    'index' identity, as PADC) draws a proposal a0_i in {none, repair,
    renovate, restrict} per asset.
    Stage 2 (coordination): for every asset whose proposal reduces capacity
    (renovate or restrict) and for which 'none' is feasible, a second shared
    MLP decides keep / defer. Defer executes 'none' this epoch. The gate of
    asset i sees its 9 per-asset features, the one-hot of a0_i, its
    single-closure travel cost (normalized; zeros if the instance lacks it),
    a learned 8-dim embedding e_i, and the sums of the embeddings of the OTHER
    assets that are closed this epoch (ongoing renovations + proposed
    renovations) and of the other proposed restrictions, plus the two counts
    / N. Through e_i and the embedding sums the gate can learn pairwise
    conflicts ("do not close i while j is closed"), which the factorised
    proposal cannot represent.

    The stored action is the code a0 + 4 * keep (keep = 1 for an asset without
    a gate), so the PPO update can re-score both stages teacher-forced on the
    stored proposals; `executed(code)` gives the action the env runs. The
    per-asset log-probability is log pi1(a0_i) + gated_i * log pi2(keep_i).
    The keep logit starts at +KEEP_BIAS (p_keep ~ 0.9), so the untrained gate
    lets most proposals through.
    """

    EMB_DIM = 8
    KEEP_BIAS = 2.2
    RENOVATE, RESTRICT = 2, 3

    def __init__(self, input_dim: int, n_assets: int, n_actions: int = 4,
                 hidden_dims: list[int] | None = None, lr: float = 1e-3,
                 closure_cost: 'np.ndarray | None' = None):
        import torch
        import torch.nn as nn
        if n_actions != 4:
            raise ValueError("the coordination actor assumes the 4-action set")
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.input_dim = input_dim
        self.n_assets = n_assets
        self.n_actions = n_actions
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.finite_horizon = input_dim == 5 * n_assets + 1
        self.proposer = PerAssetPolicyNetwork(input_dim, n_assets, n_actions, hidden_dims, lr)
        cc = (np.zeros(n_assets) if closure_cost is None
              else np.asarray(closure_cost, dtype=np.float64))
        cc = cc / cc.mean() if cc.mean() > 0 else cc
        self._closure = torch.as_tensor(cc, dtype=torch.float32)          # (N,)
        self.gate_dim = 9 + n_actions + 1 + 3 * self.EMB_DIM + 2
        layers, in_dim = [], self.gate_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 2))                               # (defer, keep)
        coord = nn.Sequential(*layers)
        with torch.no_grad():
            coord[-1].bias.copy_(torch.tensor([0.0, self.KEEP_BIAS]))
        self._model = nn.ModuleDict({'prop': self.proposer._model, 'coord': coord,
                                     'emb': nn.Embedding(n_assets, self.EMB_DIM)}).float()
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """(B, N, 4) PROPOSAL logits (what probes and diagnostics read)."""
        return self.proposer.forward(x)

    def gated(self, a0: 'torch.Tensor', mask: 'torch.Tensor') -> 'torch.Tensor':
        """(B, N) bool: the proposal reduces capacity and 'none' is feasible."""
        return ((a0 == self.RENOVATE) | (a0 == self.RESTRICT)) & mask[..., 0]

    def gate_logits(self, x: 'torch.Tensor', a0: 'torch.Tensor') -> 'torch.Tensor':
        """(B, N, 2) defer/keep logits given the proposals a0 (B, N)."""
        import torch
        import torch.nn.functional as F
        B, N = x.shape[0], self.n_assets
        feats = _per_asset_feats(x, N, self.finite_horizon, self.proposer._idx)  # (B, N, 9)
        h = x[:, N:2 * N]
        closed = ((h > 0) | (a0 == self.RENOVATE)).float()                # (B, N)
        restr = (a0 == self.RESTRICT).float()
        E = self._model['emb'].weight                                     # (N, k)
        m_closed = closed @ E                                             # (B, k)
        m_restr = restr @ E
        e = E.unsqueeze(0).expand(B, N, -1)
        m_c = m_closed.unsqueeze(1) - closed.unsqueeze(-1) * e            # others only
        m_r = m_restr.unsqueeze(1) - restr.unsqueeze(-1) * e
        counts = torch.stack([closed.sum(1), restr.sum(1)], dim=-1) / N   # (B, 2)
        inp = torch.cat([feats, F.one_hot(a0, self.n_actions).float(),
                         self._closure.view(1, N, 1).expand(B, N, 1), e, m_c, m_r,
                         counts.unsqueeze(1).expand(B, N, 2)], dim=-1)
        return self._model['coord'](inp.reshape(B * N, self.gate_dim)).view(B, N, 2)

    @staticmethod
    def executed(code: np.ndarray) -> np.ndarray:
        """Stored code a0 + 4 * keep -> the action the env runs."""
        code = np.asarray(code)
        return np.where(code >= 4, code - 4, 0)

    def act(self, x: 'torch.Tensor', mask: np.ndarray, greedy: bool, resolve=None) -> tuple:
        """One state (x: (1, input_dim)). Returns (code (N,), executed (N,),
        summed log-prob, mask) — argmax at both stages when greedy.

        resolve (zone guard, 2026-12-08): callable (proposal logits (N, 4), mask, pick) ->
        (a0 (N,), mask) that draws the proposal under the guard's masked factorisation
        (PPOAgent._guard_resolve). The returned mask, with the guard's rows, is the one the
        update re-scores stage 1 with. Deferring at stage 2 only removes closures, so the
        executed action stays admissible (a subset of a non-cutting closed set never cuts)."""
        import torch
        from torch.distributions import Categorical
        logits1 = self.proposer.forward(x)
        if resolve is not None:
            pick = ((lambda lg: lg.argmax(dim=-1)) if greedy
                    else (lambda lg: Categorical(logits=lg).sample()))
            a0_1, mask = resolve(logits1[0], mask, pick)
            a0 = torch.as_tensor(a0_1).long().unsqueeze(0)
        m = torch.as_tensor(mask).unsqueeze(0)
        d1 = Categorical(logits=logits1.masked_fill(~m, -1e9))
        if resolve is None:
            a0 = d1.probs.argmax(dim=-1) if greedy else d1.sample()       # (1, N)
        d2 = Categorical(logits=self.gate_logits(x, a0))
        g = self.gated(a0, m)
        keep = d2.probs.argmax(dim=-1) if greedy else d2.sample()
        keep = torch.where(g, keep, torch.ones_like(keep))
        lp = d1.log_prob(a0) + g.float() * d2.log_prob(keep)
        code = (a0 + 4 * keep)[0].numpy()
        return code, self.executed(code), float(lp.sum()), np.asarray(mask)

    def asset_log_probs(self, x: 'torch.Tensor', code: 'torch.Tensor',
                        mask: 'torch.Tensor') -> tuple:
        """Teacher-forced per-asset (log-prob, entropy), both (B, N), of the
        stored codes: stage 1 + (gated assets) stage 2."""
        from torch.distributions import Categorical
        a0, keep = code % 4, code // 4
        d1 = Categorical(logits=self.proposer.forward(x).masked_fill(~mask, -1e9))
        d2 = Categorical(logits=self.gate_logits(x, a0))
        g = self.gated(a0, mask).float()
        return (d1.log_prob(a0) + g * d2.log_prob(keep),
                d1.entropy() + g * d2.entropy())


def _per_asset_feats(x: 'torch.Tensor', n_assets: int, finite_horizon: bool,
                     idx: 'torch.Tensor') -> 'torch.Tensor':
    """(B, 5N[+1]) flat state → (B, N, 9) per-asset observations
    [d_i, h_i, ell_i, r_i, n_fail_i, idx_i, mean_d, mean_n_fail, t_norm]
    (PerAssetPolicyNetwork's layout, shared with the AR actor)."""
    import torch
    B = x.shape[0]
    N = n_assets
    d, h, ell, r, nf = (x[:, i * N:(i + 1) * N] for i in range(5))
    t = (x[:, 5 * N:5 * N + 1] if finite_horizon
         else torch.zeros(B, 1, dtype=x.dtype, device=x.device))
    idx = idx.expand(B, N)
    mean_d = d.mean(dim=1, keepdim=True).expand(B, N)
    mean_nf = nf.mean(dim=1, keepdim=True).expand(B, N)
    t_col = t.expand(B, N)
    return torch.stack([d, h, ell, r, nf, idx, mean_d, mean_nf, t_col], dim=-1)


class ARPolicyNetwork:
    """Autoregressive per-asset actor (exp4-collapse AR arm, 2026-10-07).

    Assets are decided one at a time in a fixed `order`; the decision for
    asset i sees its 9 per-asset features (as PerAssetPolicyNetwork), a 4N
    one-hot of the actions already committed this epoch (zeros for undecided
    assets — the LocalSearchStopDecomposition layout) and its position k/N.
    ONE shared MLP maps that to 4 logits. The joint log-probability is the sum
    of the conditional log-probabilities. Unlike the factorised actors this
    can represent "do not start asset j when asset i starts this epoch".

    `forward(x)` is deliberately unsupported: the logits depend on the
    committed prefix. Use `teacher_forced(x, actions)` (batched, for the PPO
    update: one forward of B*N rows) or `decode(x, mask, pick)` (sequential,
    for acting). `order` is persisted with the agent (ppo_norm.pt).
    """

    def __init__(self, input_dim: int, n_assets: int, n_actions: int = 4,
                 hidden_dims: list[int] | None = None, lr: float = 1e-3,
                 order=None):
        import torch
        import torch.nn as nn
        if hidden_dims is None:
            hidden_dims = [256, 256]
        self.input_dim = input_dim
        self.n_assets = n_assets
        self.n_actions = n_actions
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.finite_horizon = input_dim == 5 * n_assets + 1
        self.in_dim = 9 + n_actions * n_assets + 1
        layers = []
        in_dim = self.in_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self._model = nn.Sequential(*layers).float()
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=lr)
        self._idx = torch.arange(n_assets, dtype=torch.float32).unsqueeze(0) / n_assets
        self.set_order(np.arange(n_assets) if order is None else order)

    def set_order(self, order) -> None:
        import torch
        order = np.asarray(order, dtype=int)
        if sorted(order.tolist()) != list(range(self.n_assets)):
            raise ValueError("AR order must be a permutation of range(n_assets)")
        self.order = order
        self.position = np.empty(self.n_assets, dtype=int)   # position[i] = k with order[k] = i
        self.position[order] = np.arange(self.n_assets)
        pos = torch.as_tensor(self.position, dtype=torch.float32)
        # prefix[i, 4j:4j+4] = 1 when asset j is decided before asset i
        before = (pos.unsqueeze(1) > pos.unsqueeze(0))               # (N, N): j before i
        self._prefix = before.repeat_interleave(self.n_actions, dim=1).float()   # (N, 4N)
        self._pos_feat = (pos / self.n_assets).view(1, self.n_assets, 1)

    def forward(self, x):
        raise NotImplementedError(
            "ARPolicyNetwork has no prefix-free forward(); use teacher_forced(x, actions) "
            "or decode(x, mask, pick).")

    def teacher_forced(self, x: 'torch.Tensor', actions: 'torch.Tensor') -> 'torch.Tensor':
        """(B, F) states, (B, N) long actions → (B, N, 4) logits in asset
        indexing, each row conditioned on the recorded actions of the assets
        decided before it."""
        import torch
        import torch.nn.functional as F
        B = x.shape[0]
        N, A = self.n_assets, self.n_actions
        feats = _per_asset_feats(x, N, self.finite_horizon, self._idx)        # (B, N, 9)
        oh = F.one_hot(actions.long(), A).to(x.dtype).view(B, 1, N * A)        # (B, 1, 4N)
        ctx = oh.expand(B, N, N * A) * self._prefix.unsqueeze(0)              # (B, N, 4N)
        pos = self._pos_feat.expand(B, N, 1).to(x.dtype)
        inp = torch.cat([feats, ctx, pos], dim=-1)                             # (B, N, in_dim)
        return self._model(inp.reshape(B * N, self.in_dim)).view(B, N, A)

    def decode(self, x: 'torch.Tensor', mask: np.ndarray, pick, partner=None):
        """Sequential decoding for one state. `pick(dist) -> (1,) long` picks
        from a Categorical (sample or argmax). With `partner` (N, N) bool the
        pair rule is applied on the fly: a renovation blocks action 2 for the
        asset's still-undecided partners. Returns (action (N,) long, log_prob
        float, final mask (N, 4) bool)."""
        import torch
        from torch.distributions import Categorical
        N, A = self.n_assets, self.n_actions
        mask = mask.copy()
        feats = _per_asset_feats(x, N, self.finite_horizon, self._idx)[0]     # (N, 9)
        committed = torch.zeros(N * A, dtype=x.dtype)
        action = torch.zeros(N, dtype=torch.long)
        decided = np.zeros(N, dtype=bool)
        log_prob = 0.0
        for k, i in enumerate(self.order):
            i = int(i)
            inp = torch.cat([feats[i], committed, torch.tensor([k / N], dtype=x.dtype)])
            logits = self._model(inp.unsqueeze(0))[0]
            logits = logits.masked_fill(~torch.as_tensor(mask[i]), -1e9)
            dist = Categorical(logits=logits.unsqueeze(0))
            a = pick(dist)
            a_i = int(a.reshape(-1)[0])
            log_prob += float(dist.log_prob(a.reshape(1))[0])
            action[i] = a_i
            committed[i * A + a_i] = 1.0
            decided[i] = True
            if partner is not None and a_i == 2:
                js = np.flatnonzero(partner[i] & ~decided)
                if js.size:
                    mask[js, 2] = False
        return action, log_prob, mask


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def build_policy_input(
    state: State,
    n_assets: int,
    T: int | None,
    finite_horizon: bool,
) -> np.ndarray:
    """Flat, scale-normalized input vector for the (neural) PolicyNetwork.

    state.features() = [d, h, ell, r, n_fail] (shape 5N). All columns are ~[0,1]
    except n_fail in [0, T], which would otherwise dominate the input and hurt
    conditioning of the MLP. We rescale the n_fail block by 1/T so every column
    is ~O(1) (matching the static scaling used by the PPO actor/critic).

    When finite_horizon, the normalized epoch t/T is appended (giving 5N+1), so
    the produced vector matches the input_dim the network was built with — this
    also fixes the latent 5N vs 5N+1 mismatch in the actor-critic / NNPolicy
    paths, which previously fed only 5N features.
    """
    denom = max(int(T), 1) if T else 1
    feat = state.features().astype(np.float32)
    feat[4 * n_assets:5 * n_assets] = feat[4 * n_assets:5 * n_assets] / denom
    if finite_horizon:
        feat = np.concatenate([feat, np.array([state.t / denom], dtype=np.float32)])
    return feat


def _asset_features(
    state: State,
    env_config: EnvConfig,
    use_global_context: bool,
    t: int | None = None,
) -> np.ndarray:
    """
    Build per-asset feature matrix.

    Base (6 features per asset):
        [d[i], h[i], ell[i], r[i], n_fail[i], i/(N-1)]

    With global context (9 features per asset):
        + [mean(d), mean(n_fail), t/(T-1)]

    Returns shape (N, F).
    """
    N = env_config.n_assets
    s = state
    idx = np.arange(N) / max(N - 1, 1)  # normalised asset index

    base = np.column_stack([s.d, s.h, s.ell, s.r, s.n_fail, idx])  # (N, 6)

    if use_global_context:
        mean_d = np.full(N, s.d.mean())
        mean_nf = np.full(N, s.n_fail.mean())
        T = env_config.T
        t_val = float(s.t if t is None else t)
        t_norm = np.full(N, t_val / max(T - 1, 1))
        base = np.column_stack([base, mean_d, mean_nf, t_norm])  # (N, 9)

    return base


def _build_dataset(
    states: list[State],
    actions_matrix: np.ndarray,
    env_config: EnvConfig,
    use_global_context: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Flatten (len(states) × N) samples from a list of states and action matrix.
    Returns X: (M, F), y: (M,) int.
    """
    rows = []
    targets = []
    for k, s in enumerate(states):
        feats = _asset_features(s, env_config, use_global_context)  # (N, F)
        rows.append(feats)
        targets.append(actions_matrix[k])  # (N,)
    X = np.vstack(rows)          # (len*N, F)
    y = np.concatenate(targets)  # (len*N,)
    return X.astype(np.float32), y.astype(int)


# ---------------------------------------------------------------------------
# XGBoostPolicy
# ---------------------------------------------------------------------------

class XGBoostPolicy:
    """
    Per-asset XGBClassifier trained over all assets with shared parameters.

    Features per asset:
        [d[i], h[i], ell[i], r[i], n_fail[i], i/(N-1)]
        optionally + [mean(d), mean(n_fail), t/(T-1)]

    Refit from scratch on each fit() call (like XGBoostValueFn).
    """

    DEFAULT_PARAMS: dict = {
        'n_estimators': 200,
        'max_depth': 8,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'n_jobs': -1,
        'verbosity': 0,
    }

    def __init__(
        self,
        n_assets: int,
        env_config: EnvConfig,
        use_global_context: bool = True,
        clf_kwargs: dict | None = None,
    ):
        self.n_assets = n_assets
        self.env_config = env_config
        self.use_global_context = use_global_context
        self._params = {**self.DEFAULT_PARAMS, **(clf_kwargs or {})}
        self._clf = None
        self._fitted = False

    def predict(self, state: State) -> np.ndarray:
        """Return per-asset action array shape (N,) int."""
        if not self._fitted:
            return np.zeros(self.n_assets, dtype=int)
        X = _asset_features(state, self.env_config, self.use_global_context)
        return self._clf.predict(X).astype(int)

    # act() alias so this class can serve as a rollout policy after switching
    def act(self, state: State) -> np.ndarray:
        return self.predict(state)

    def fit(self, states: list[State], actions_matrix: np.ndarray) -> None:
        """
        Refit classifier from scratch.
        actions_matrix: shape (len(states), N) int — rollout-optimal actions.
        """
        import xgboost as xgb

        X, y = _build_dataset(states, actions_matrix, self.env_config, self.use_global_context)
        self._clf = xgb.XGBClassifier(num_class=4, **self._params)
        self._clf.fit(X, y)
        self._fitted = True

    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump({
                'clf': self._clf,
                'fitted': self._fitted,
                'params': self._params,
            }, f)

    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._clf = data['clf']
        self._fitted = data['fitted']
        self._params = data['params']


# ---------------------------------------------------------------------------
# NNPolicy
# ---------------------------------------------------------------------------

class NNPolicy:
    """
    Thin wrapper around PolicyNetwork.

    predict(state) → (N,) int argmax.
    fit(states, actions_matrix): supervised cross-entropy (imitation).
    """

    def __init__(self, network: PolicyNetwork, lr: float = 1e-3):
        """
        network: PolicyNetwork instance.
        lr: learning rate (overrides network.lr for future calls).
        """
        self.network = network
        self.lr = lr

    def predict(self, state: State) -> np.ndarray:
        """Greedy (argmax) action per asset, shape (N,)."""
        import torch
        net = self.network
        feat = build_policy_input(state, net.n_assets, net.T, net.finite_horizon)
        x = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = self.network.forward(x)  # (1, N, 4)
            actions = logits.squeeze(0).argmax(dim=-1)  # (N,)
        return actions.numpy().astype(int)

    # act() alias so this class can serve as a rollout policy after switching
    def act(self, state: State) -> np.ndarray:
        return self.predict(state)

    def fit(self, states: list[State], actions_matrix: np.ndarray) -> None:
        """
        Cross-entropy imitation loss.
        actions_matrix: (B, N) int.
        """
        import torch
        import torch.nn.functional as F

        net = self.network
        X = torch.tensor(
            np.stack([build_policy_input(s, net.n_assets, net.T, net.finite_horizon)
                      for s in states]),
            dtype=torch.float32,
        )  # (B, 5N) or (B, 5N+1)
        Y = torch.tensor(actions_matrix, dtype=torch.long)  # (B, N)

        self.network._model.train()
        logits = self.network.forward(X)  # (B, N, 4)
        B, N, A = logits.shape
        loss = F.cross_entropy(logits.view(B * N, A), Y.view(B * N))

        self.network._optimizer.zero_grad()
        loss.backward()
        self.network._optimizer.step()

    def save(self, path: str) -> None:
        import torch
        if self.network._model is not None:
            torch.save(self.network._model.state_dict(), path)

    def load(self, path: str) -> None:
        import torch
        if self.network._model is not None:
            self.network._model.load_state_dict(torch.load(path))
