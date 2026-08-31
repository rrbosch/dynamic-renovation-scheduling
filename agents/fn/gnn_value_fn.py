"""Graph-attention value function over the road network's link graph.

Round-5 arm I (campaign report §9f-Q gap 1): every previous V' is flat or
per-asset-with-global-means — no architecture sees the network topology, yet
congestion synergy between links sharing routes is the coupling that drives
most of the cost and the entire anticipation gap. This VFA puts the inductive
bias where the problem structure is: nodes = bidirectional links (assets AND
non-asset links, so congestion can propagate through uncontrolled roads),
edges = links sharing a road-network endpoint, message passing = masked graph
attention. The value head sum-pools asset-node embeddings (value ≈ sum of
per-asset contributions, corrected by neighborhood context) plus a mean-pool
over all nodes for global congestion state.

Implemented with plain torch — no torch_geometric / dgl dependency (laptop +
Snellius environments are fixed): the graph is small (Sioux Falls L=38), so
dense (L, L) masked attention is faster than sparse gather anyway.

References
----------
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y.
  (2018). "Graph Attention Networks." ICLR. — The GAT layer used here.
- Khalil, E., Dai, H., Zhang, Y., Dilkina, B., Song, L. (2017). "Learning
  Combinatorial Optimization Algorithms over Graphs." NeurIPS. — Graph
  embeddings as value functions for greedy combinatorial decisions.
- Bengio, Y., Lodi, A., Prouvost, A. (2021). "Machine learning for
  combinatorial optimization: a methodological tour d'horizon." EJOR 290(2).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from agents.fn.value_fn import ValueFn
from env.mdp import State
from env.network import NetworkData


class GATLayer(nn.Module):
    """Dense masked multi-head graph attention (module-level so the whole value
    function pickles — checkpointing deep-copies and pickles it; a nested class
    here killed the round-5 dqn_gnn run at its first checkpoint)."""

    def __init__(self, in_dim: int, out_dim: int, heads: int, adj: torch.Tensor):
        super().__init__()
        assert out_dim % heads == 0
        self.dh = out_dim // heads
        self.heads = heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dh))
        self.a_dst = nn.Parameter(torch.empty(heads, self.dh))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.register_buffer('mask', torch.where(adj, 0.0, -torch.inf))

    def forward(self, x):                      # x: (B, L, in_dim)
        B = x.shape[0]
        h = self.W(x).view(B, -1, self.heads, self.dh)      # (B,L,K,dh)
        e_src = (h * self.a_src).sum(-1)                    # (B,L,K)
        e_dst = (h * self.a_dst).sum(-1)
        # e[b,i,j,k] = leakyrelu(e_src[b,i,k] + e_dst[b,j,k])
        e = torch.nn.functional.leaky_relu(
            e_src.unsqueeze(2) + e_dst.unsqueeze(1), 0.2)   # (B,L,L,K)
        att = torch.softmax(e + self.mask[None, :, :, None], dim=2)
        out = torch.einsum('bijk,bjkd->bikd', att, h)       # (B,L,K,dh)
        return out.reshape(B, -1, self.heads * self.dh)


class _GNNNet(nn.Module):
    """GAT stack + pooled value head (module-level for picklability, see above)."""

    def __init__(self, gats: nn.ModuleList, asset_link: np.ndarray, hidden_dim: int):
        super().__init__()
        self.gats = gats
        self.register_buffer('al', torch.tensor(asset_link, dtype=torch.long))
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
                                  nn.Linear(hidden_dim, 1))

    def forward(self, x):
        for g in self.gats:
            x = torch.nn.functional.elu(g(x))
        pooled = torch.cat([x[:, self.al, :].sum(dim=1),
                            x.mean(dim=1)], dim=-1)          # (B, 2H)
        return self.head(pooled).squeeze(-1)


def build_link_graph(network: NetworkData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(adjacency (L,L) bool, static features (L,3), asset->link map (N,)).

    Adjacency: links sharing a road-network endpoint (self-loops included).
    Static features per link: [capacity, free-flow time, is_asset], capacity
    and fftt normalized to their maxima. Asset i maps to the link whose
    forward directed edge matches asset_edges[i, 0].
    """
    le = network.link_edges
    if le is None:
        raise ValueError("GNNValueFn requires NetworkData.link_edges (bidirectional links).")
    L = len(le)
    fwd = le[:, 0]
    ends = network.edge_list[fwd]                       # (L, 2) endpoint nodes
    adj = np.zeros((L, L), dtype=bool)
    for i in range(L):
        a, b = ends[i]
        shared = (ends == a).any(axis=1) | (ends == b).any(axis=1)
        adj[i] = shared
    np.fill_diagonal(adj, True)

    asset_link = np.empty(network.n_assets, dtype=int)
    fwd_to_link = {int(e): j for j, e in enumerate(fwd)}
    for i, e in enumerate(network.asset_edges[:, 0]):
        asset_link[i] = fwd_to_link[int(e)]

    cap = network.nominal_capacities[fwd].astype(np.float64)
    fft = network.free_flow_tt[fwd].astype(np.float64)
    is_asset = np.zeros(L)
    is_asset[asset_link] = 1.0
    static = np.stack([cap / max(cap.max(), 1e-9),
                       fft / max(fft.max(), 1e-9),
                       is_asset], axis=1)               # (L, 3)
    return adj, static, asset_link


class GNNValueFn(ValueFn):
    """GAT over the link graph; value head on pooled asset embeddings.

    Node input (F=9): [d, h, ell, r, n_fail/10, t/T_norm] dynamic (zeros on
    non-asset links) ⊕ [cap, fftt, is_asset] static. Fixed input scaling
    (state variables are already ~O(1)); targets are z-scored with stats
    frozen on the first fit, exactly like NeuralValueFn (essential — see
    agents-internals: un-normalized euro targets collapse an MLP).

    Baselines: 'epoch' composes (it only reads t); 'heuristic_state' is
    rejected (its b_h is an XGBoost on flat features). Feature augmenters are
    rejected (the surrogate features are flat columns; graph-native congestion
    features are future work)."""

    prefers_full_dataset: bool = False   # SGD on sampled batches, like NeuralValueFn

    def __init__(self, network: NetworkData, finite_horizon: bool = True,
                 hidden_dim: int = 64, n_heads: int = 4, n_layers: int = 2,
                 lr: float = 1e-3, epochs: int = 50, batch_size: int = 256,
                 T_norm: float = 200.0):
        self.finite_horizon = finite_horizon
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.T_norm = float(T_norm)
        adj, static, asset_link = build_link_graph(network)
        self._adj = adj
        self._static = static
        self._asset_link = asset_link
        self._L = adj.shape[0]
        self._model = None
        self._optimizer = None
        self._y_mean: float | None = None
        self._y_std: float | None = None

    def set_baseline_mode(self, mode: str) -> None:
        if mode == 'heuristic_state':
            raise ValueError("GNNValueFn does not support the 'heuristic_state' "
                             "baseline (b_h is a flat-feature XGBoost).")
        super().set_baseline_mode(mode)

    def set_feature_augmenter(self, augmenter) -> None:
        raise ValueError("GNNValueFn does not support flat feature augmenters; "
                         "its features are graph-native.")

    # ---- features: (n, L, 9) node-feature tensor -------------------------
    def _feats(self, states: list[State]) -> np.ndarray:
        n = len(states)
        L = self._L
        X = np.zeros((n, L, 9), dtype=np.float32)
        al = self._asset_link
        X[:, al, 0] = np.stack([s.d for s in states])
        X[:, al, 1] = np.stack([s.h for s in states])
        X[:, al, 2] = np.stack([s.ell for s in states])
        X[:, al, 3] = np.stack([s.r for s in states])
        X[:, al, 4] = np.stack([s.n_fail for s in states]) / 10.0
        if self.finite_horizon:
            t = np.fromiter((s.t for s in states), dtype=np.float32, count=n)
            X[:, :, 5] = (t / self.T_norm)[:, None]
        X[:, :, 6:9] = self._static[None, :, :]
        return X

    # ---- model -----------------------------------------------------------
    def _build(self) -> None:
        L, H, K = self._L, self.hidden_dim, self.n_heads
        adj = torch.tensor(self._adj)

        layers = []
        in_dim = 9
        for _ in range(self.n_layers):
            layers.append(GATLayer(in_dim, H, K, adj))
            in_dim = H
        self._gat_layers = nn.ModuleList(layers)

        self._model = _GNNNet(self._gat_layers, self._asset_link, H).float()
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

    # ---- fit / predict ---------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        import torch
        import torch.nn.functional as F

        if self._model is None:
            self._build()
        if self._y_mean is None:                       # frozen on first fit
            self._y_mean = float(y.mean())
            y_std = float(y.std())
            self._y_std = y_std if y_std > 1e-8 else 1.0

        yn = (y - self._y_mean) / self._y_std
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(yn, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size,
                                             shuffle=True)
        self._model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                self._optimizer.zero_grad()
                loss = F.mse_loss(self._model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                self._optimizer.step()

        self._model.eval()
        with torch.no_grad():
            y_pred = self._model(X_t).numpy() * self._y_std + self._y_mean
        rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
        prmse = rmse / (abs(float(y.mean())) + 1e-12)
        n = len(y)
        true_ranks = np.argsort(np.argsort(y))
        pred_ranks = np.argsort(np.argsort(y_pred))
        rank_error = float(np.mean(np.abs(true_ranks - pred_ranks) / n))
        self.last_fit_metrics = {'prmse': prmse, 'rank_error': rank_error}
        print(f"proportional RMSE: {prmse:.4f}  |  rank error: {rank_error:.4f} (GNN, in-sample)")

    def predict(self, states: list[State]) -> np.ndarray:
        import torch
        if self._model is None:
            return np.zeros(len(states))
        X = self._feats(states)
        self._model.eval()
        preds = np.empty(len(states), dtype=np.float64)
        with torch.no_grad():
            for lo in range(0, len(states), 1024):     # bound peak memory
                xb = torch.tensor(X[lo:lo + 1024], dtype=torch.float32)
                preds[lo:lo + 1024] = self._model(xb).numpy()
        preds = preds * self._y_std + self._y_mean
        preds = self._inverse_target(preds)
        if self._baseline_enabled:
            preds = preds + self._baseline_for(states)
        return np.maximum(preds, 0.01)

    # ---- persistence -----------------------------------------------------
    def save(self, path: str) -> None:
        import torch
        torch.save({
            'state_dict': self._model.state_dict() if self._model else None,
            'y_mean': self._y_mean, 'y_std': self._y_std,
            'hidden_dim': self.hidden_dim, 'n_heads': self.n_heads,
            'n_layers': self.n_layers,
            'baseline': self._baseline,
            'baseline_enabled': self._baseline_enabled,
            'target_transform': self._target_transform,
        }, path)

    def load(self, path: str) -> None:
        import torch
        data = torch.load(path, weights_only=False)
        self.hidden_dim = data['hidden_dim']
        self.n_heads = data['n_heads']
        self.n_layers = data['n_layers']
        self._y_mean = data['y_mean']
        self._y_std = data['y_std']
        self._baseline = data.get('baseline')
        self._baseline_enabled = data.get('baseline_enabled', False)
        self._target_transform = data.get('target_transform', 'identity')
        if data['state_dict'] is not None:
            self._build()
            self._model.load_state_dict(data['state_dict'])
