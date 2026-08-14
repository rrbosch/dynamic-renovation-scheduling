"""Screen engineered features for a linear post-decision-state value function.

Data source: a replay buffer pickle (``training/buffer.py`` ``Transition`` list,
saved as ``checkpoints/ep_*/buffer.pkl``), which stores exactly
post-decision state | direct cost | next state per step, plus the episode id
and the epoch index ``t`` inside each ``State``.

Pipeline:
  1. Rebuild episodes from the buffer (group by ``Transition.episode``, order by
     ``state.t``). Buffer eviction (stochastic_knockout / lowest_error) leaves
     holes, so per episode only the largest contiguous *tail* ending in
     ``done=True`` is used — a discounted cost-to-go only needs the future.
  2. Compute the target at a caller-chosen discount rate gamma:
         G_t = sum_{k>=t} gamma^(k-t) c_k
     Default target is the future-only return G_t - c_t, matching the ADP
     convention for V(post-state) used in the trainer (see
     ``Trainer._fit_heuristic_state_baseline``: ``ys.append(rets[i] - ep_costs[i])``).
     With ``--advantage`` the target becomes the advantage w.r.t. states at the
     same epoch: y - b(t), where b(t) is the epoch-mean of y estimated from the
     TRAIN episodes of each CV fold (linear interpolation over t for epochs the
     fold never saw). This removes the dominant pure-time value decay and asks
     which state features predict being better/worse than average *at that t* —
     the same role as the trainer's advantage_baseline b(t).
  3. Build base features from the post-decision state (interpretable network
     aggregates by default, or the raw 5N per-asset layout with ``--features raw``).
  4. Generate engineered candidates: f^2, 1/(f+eps) (on min-max-scaled f), and
     all pairwise products f_a*f_b.
  5. Score every candidate by the exact delta-R^2 it adds to a ridge base model
     under episode-grouped K-fold CV (bordered/Schur-complement refit, so each
     candidate is an exact one-column ridge extension, vectorised in chunks).
     Grouped CV matters: ungrouped CV leaks within-episode near-duplicates and
     overstates fit quality (same rationale as vf_thinning in the codebase).
  6. Greedy forward selection over the top candidates reports how far the
     linear model can be pushed by stacking the winners.

Usage (from the repo root):
  python experiments/pds_feature_analysis.py results/exp0/sf20_adp2_ctrl_emptyinit
      [--gamma 0.97 0.99] [--features agg|raw] [--component total|travel]
      [--max-episodes 300] [--folds 5] [--top-k 20]

Outputs: a ranked candidate table on stdout and CSVs under
``results/feature_analysis/`` (one candidates.csv + selection.csv per gamma).
Scaling note: base features are min-max scaled to [0,1] on the full sample
before transforms. For squares/interactions this does not change delta-R^2
(affine reparametrisation absorbed by the linear base terms); for the inverse
it *defines* the transform — 1/(f+eps) with --inv-eps (default 0.1) on the
scaled feature, since raw features contain exact zeros.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

# Needed so pickle can resolve the stored classes.
from training.buffer import Transition  # noqa: F401,E402
from env.mdp import State  # noqa: F401,E402


# ---------------------------------------------------------------------------
# Buffer / config resolution
# ---------------------------------------------------------------------------

def resolve_buffer_path(path: Path) -> Path:
    """Accept a buffer.pkl, a checkpoint dir, or a run dir (latest checkpoint)."""
    if path.is_file():
        return path
    direct = path / 'buffer.pkl'
    if direct.is_file():
        return direct
    ckpts = sorted((path / 'checkpoints').glob('ep_*/buffer.pkl'),
                   key=lambda p: int(p.parent.name.split('_')[-1]))
    if ckpts:
        return ckpts[-1]
    raise FileNotFoundError(f"No buffer.pkl found under {path}")


def resolve_instance(buffer_path: Path) -> dict | None:
    """Walk up to the run dir, read config.json -> instance json (gamma, c_ren, ...)."""
    for parent in buffer_path.parents:
        cfg_path = parent / 'config.json'
        if not cfg_path.is_file():
            continue
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
            inst_rel = cfg.get('instance')
            if not inst_rel:
                continue
            for base in (_ROOT, parent):
                ip = base / inst_rel
                if ip.is_file():
                    with open(ip) as f:
                        return json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
    return None


def run_tag(buffer_path: Path) -> str:
    parts = buffer_path.resolve().parts
    if 'results' in parts:
        i = len(parts) - 1 - parts[::-1].index('results')
        tail = [p for p in parts[i + 1:] if p not in ('checkpoints',)
                and not p.startswith('ep_') and p != 'buffer.pkl']
        if tail:
            return '_'.join(tail)
    return buffer_path.parent.name


# ---------------------------------------------------------------------------
# Episode reconstruction + targets
# ---------------------------------------------------------------------------

def group_episodes(transitions: list) -> dict:
    """Group transitions by episode id; fall back to sequential done-splitting
    for pre-`episode`-field buffers (only sound for FIFO buffers)."""
    if all(getattr(tr, 'episode', -1) == -1 for tr in transitions):
        groups, cur, gid = {}, [], 0
        for tr in transitions:
            cur.append(tr)
            if tr.done:
                groups[gid] = cur
                gid += 1
                cur = []
        return groups
    groups = {}
    for tr in transitions:
        groups.setdefault(getattr(tr, 'episode', -1), []).append(tr)
    return groups


def salvage_tail(group: list) -> list | None:
    """Largest contiguous-t suffix ending at a done=True transition.

    Eviction punches holes anywhere; a hole at t invalidates targets for all
    steps <= t but not after it. Duplicate t values or an interior done (id
    collision) terminate the walk — nothing corrupted ever enters the tail.
    """
    g = sorted(group, key=lambda tr: int(tr.state.t))
    if not g or not bool(g[-1].done):
        return None
    tail = [g[-1]]
    for tr in reversed(g[:-1]):
        if bool(tr.done) or int(tr.state.t) != int(tail[-1].state.t) - 1:
            break
        tail.append(tr)
    tail.reverse()
    return tail


def episode_costs(block: list, component: str) -> np.ndarray:
    if component == 'travel':
        return np.array([float(getattr(tr, 'cost_travel', 0.0)) for tr in block])
    return np.array([float(tr.cost) for tr in block])


def discounted_targets(costs: np.ndarray, gamma: float,
                       include_direct: bool,
                       window: int | None = None) -> np.ndarray:
    """Future-only discounted cost-to-go; ``window`` truncates the sum to the
    next n steps (n-step sliding window, cut at the terminal)."""
    if window is None:
        G = np.zeros_like(costs)
        acc = 0.0
        for i in range(len(costs) - 1, -1, -1):
            acc = costs[i] + gamma * acc
            G[i] = acc
        return G if include_direct else G - costs
    L = len(costs)
    g_pow = gamma ** np.arange(L)
    P = np.cumsum(g_pow * costs)
    i = np.arange(L)
    m = np.minimum(i + window, L - 1)
    y = (P[m] - P[i]) / g_pow            # sum_{j=1..n} gamma^j c_{i+j}
    return y + costs if include_direct else y


# ---------------------------------------------------------------------------
# Base features (from the post-decision state)
# ---------------------------------------------------------------------------

def build_base_features(blocks: list, mode: str, instance: dict | None):
    states = [tr.post_state for block in blocks for tr in block]
    d = np.stack([s.d for s in states])
    h = np.stack([s.h for s in states])
    ell = np.stack([s.ell for s in states])
    r = np.stack([s.r for s in states])
    nf = np.stack([s.n_fail for s in states])
    t = np.array([float(s.t) for s in states])
    t_frac = t / max(t.max(), 1.0)
    N = d.shape[1]

    if mode == 'raw':
        names = ([f'd[{i}]' for i in range(N)] + [f'h[{i}]' for i in range(N)]
                 + [f'ell[{i}]' for i in range(N)] + [f'r[{i}]' for i in range(N)]
                 + [f'nf[{i}]' for i in range(N)] + ['t_frac'])
        X = np.concatenate([d, h, ell, r, nf, t_frac[:, None]], axis=1)
        return names, X

    names, cols = [], []

    def add(name, col):
        names.append(name)
        cols.append(col)

    add('mean_d', d.mean(1))
    add('std_d', d.std(1))
    add('min_d', d.min(1))
    add('max_d', d.max(1))
    add('frac_closed', (h > 0).mean(1))          # under renovation
    add('sum_h', h.sum(1))                       # total remaining work
    add('frac_restricted', ell.mean(1))
    add('frac_repaired', r.mean(1))
    add('frac_failed', ((nf > 0) & (h <= 0)).mean(1))   # failed & not being fixed
    add('mean_nfail', nf.mean(1))
    add('max_nfail', nf.max(1))
    add('t_frac', t_frac)
    if instance is not None:
        c_ren = np.asarray(instance.get('c_ren', []), dtype=float)
        lengths = np.asarray(instance.get('asset_lengths_m', []), dtype=float)
        if c_ren.size == N and c_ren.sum() > 0:
            add('cren_wt_d', d @ c_ren / c_ren.sum())
        if lengths.size == N and lengths.sum() > 0:
            add('len_wt_d', d @ lengths / lengths.sum())
            add('len_wt_failed', ((nf > 0) & (h <= 0)) @ lengths / lengths.sum())
    return names, np.stack(cols, axis=1)


# ---------------------------------------------------------------------------
# Engineered candidates
# ---------------------------------------------------------------------------

def make_candidate_descs(names: list[str], X01: np.ndarray) -> list[tuple]:
    """Descriptors ('sq', i) / ('inv', i) / ('int', i, j) on scaled base features.

    Squares and inverses of (near-)binary features are skipped: f^2 = f and
    1/(f+eps) is an affine remap of a binary f — both add nothing to a model
    that already contains f.
    """
    p = X01.shape[1]
    is_binary = [bool(np.all((np.abs(X01[:, j]) < 1e-9)
                             | (np.abs(X01[:, j] - 1.0) < 1e-9))) for j in range(p)]
    descs: list[tuple] = []
    for j in range(p):
        if not is_binary[j]:
            descs.append(('sq', j))
            descs.append(('inv', j))
    for a in range(p):
        for b in range(a + 1, p):
            descs.append(('int', a, b))
    return descs


def desc_name(desc: tuple, names: list[str]) -> str:
    if desc[0] == 'sq':
        return f'sq({names[desc[1]]})'
    if desc[0] == 'inv':
        return f'inv({names[desc[1]]})'
    return f'{names[desc[1]]}*{names[desc[2]]}'


def build_columns(X01: np.ndarray, descs: list[tuple], inv_eps: float) -> np.ndarray:
    cols = np.empty((X01.shape[0], len(descs)))
    for k, desc in enumerate(descs):
        if desc[0] == 'sq':
            cols[:, k] = X01[:, desc[1]] ** 2
        elif desc[0] == 'inv':
            cols[:, k] = 1.0 / (X01[:, desc[1]] + inv_eps)
        else:
            cols[:, k] = X01[:, desc[1]] * X01[:, desc[2]]
    return cols


# ---------------------------------------------------------------------------
# Ridge CV with exact one-column extensions (Schur complement)
# ---------------------------------------------------------------------------

class FoldModel:
    """Ridge fit of the base features on one fold's train split, prepared for
    exact vectorised 'add one candidate column' refits."""

    def __init__(self, Xtr, ytr, Xva, alpha):
        self.mu = Xtr.mean(0)
        self.sd = Xtr.std(0)
        self.sd[self.sd < 1e-12] = 1.0
        self.Xt = (Xtr - self.mu) / self.sd
        self.Xv = (Xva - self.mu) / self.sd
        self.ybar = ytr.mean()
        self.yc = ytr - self.ybar
        n, p = self.Xt.shape
        self.lam = alpha * n
        M = self.Xt.T @ self.Xt + self.lam * np.eye(p)
        self.cf = cho_factor(M)
        self.w0 = cho_solve(self.cf, self.Xt.T @ self.yc)
        self.base_val_pred = self.Xv @ self.w0 + self.ybar

    def screen(self, Ctr: np.ndarray, Cva: np.ndarray) -> np.ndarray:
        """Val-split predictions of (base + one candidate) ridge, per candidate."""
        cmu = Ctr.mean(0)
        csd = Ctr.std(0)
        dead = csd < 1e-9
        csd = np.where(dead, 1.0, csd)
        Ct = (Ctr - cmu) / csd
        Cv = (Cva - cmu) / csd
        B = self.Xt.T @ Ct                                   # (p, m)
        U = cho_solve(self.cf, B)
        s = (Ct * Ct).sum(0) + self.lam - (B * U).sum(0)     # Schur complement
        num = Ct.T @ self.yc - B.T @ self.w0
        beta = np.where((s > 1e-8) & ~dead, num / np.maximum(s, 1e-30), 0.0)
        return self.base_val_pred[:, None] + (Cv - self.Xv @ U) * beta[None, :]


def epoch_baseline(t_train: np.ndarray, y_train: np.ndarray):
    """b(t) = train-split epoch-mean of the target, linearly interpolated in t."""
    ts = np.unique(t_train)
    means = np.array([y_train[t_train == tt].mean() for tt in ts])
    return lambda q: np.interp(q, ts, means)


def grouped_folds(n_per_episode: list[int], n_folds: int, seed: int):
    """Episode-grouped K-fold index pairs (train_idx, val_idx)."""
    n_ep = len(n_per_episode)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_ep)
    fold_of_ep = np.empty(n_ep, dtype=int)
    fold_of_ep[order] = np.arange(n_ep) % n_folds
    starts = np.concatenate([[0], np.cumsum(n_per_episode)])
    fold_of_row = np.concatenate([
        np.full(n, fold_of_ep[e]) for e, n in enumerate(n_per_episode)])
    idx = np.arange(starts[-1])
    return [(idx[fold_of_row != k], idx[fold_of_row == k]) for k in range(n_folds)]


def screen_all(fold_models, folds, fold_yva, X01, y_global, descs, inv_eps,
               chunk):
    """Pooled-OOF SSE per candidate + global Pearson r with the target.

    ``fold_yva`` holds each fold's validation targets (advantage-transformed
    when --advantage is on); ``y_global`` is the full-sample target used only
    for the descriptive Pearson correlation.
    """
    m = len(descs)
    sse = np.zeros(m)
    pear = np.zeros(m)
    yc = y_global - y_global.mean()
    ynorm = np.sqrt((yc ** 2).sum())
    for start in range(0, m, chunk):
        batch = descs[start:start + chunk]
        C = build_columns(X01, batch, inv_eps)
        Cc = C - C.mean(0)
        Cn = np.sqrt((Cc ** 2).sum(0))
        Cn[Cn < 1e-12] = np.inf
        pear[start:start + len(batch)] = (Cc.T @ yc) / (Cn * ynorm)
        for fm, (tr_idx, va_idx), yva in zip(fold_models, folds, fold_yva):
            pred = fm.screen(C[tr_idx], C[va_idx])
            sse[start:start + len(batch)] += \
                ((pred - yva[:, None]) ** 2).sum(0)
    return sse, pear


# ---------------------------------------------------------------------------
# Main analysis per gamma
# ---------------------------------------------------------------------------

def analyse(gamma, blocks, names, Xbase, X01, descs, args, out_dir, tag,
            mc_stored):
    y_raw = np.concatenate([
        discounted_targets(episode_costs(b, args.component), gamma,
                           args.include_direct_cost, args.window)
        for b in blocks])
    t_arr = np.array([float(tr.post_state.t) for b in blocks for tr in b])
    target_desc = 'G_t' if args.include_direct_cost else 'G_t - c_t (future-only)'
    if args.window:
        target_desc += f' windowed to n={args.window} steps'
    if args.advantage:
        target_desc += ' minus epoch-mean b(t) [advantage]'
    print(f"\n=== gamma = {gamma} | target = {target_desc} "
          f"| component = {args.component} ===")
    if mc_stored is not None:
        r = np.corrcoef(y_raw, mc_stored)[0, 1]
        print(f"corr(raw target, stored mc_return - cost) = {r:.4f} "
              f"(diagnostic; stored returns may be n-step/bootstrapped and use "
              f"the training gamma)")

    n_per_ep = [len(b) for b in blocks]
    n_folds = min(args.folds, len(blocks))
    folds = grouped_folds(n_per_ep, n_folds, args.seed)

    # Per-fold targets. For --advantage, b(t) comes from the fold's TRAIN
    # episodes only, so a state is never baselined against its own fold.
    fold_ytr, fold_yva = [], []
    for tr_idx, va_idx in folds:
        if args.advantage:
            b = epoch_baseline(t_arr[tr_idx], y_raw[tr_idx])
            fold_ytr.append(y_raw[tr_idx] - b(t_arr[tr_idx]))
            fold_yva.append(y_raw[va_idx] - b(t_arr[va_idx]))
        else:
            fold_ytr.append(y_raw[tr_idx])
            fold_yva.append(y_raw[va_idx])
    # Full-sample target (descriptive stats + Pearson screen only).
    if args.advantage:
        b_all = epoch_baseline(t_arr, y_raw)
        y_global = y_raw - b_all(t_arr)
        counts = np.unique(t_arr, return_counts=True)[1]
        print(f"epoch baseline b(t): {counts.size} distinct epochs, "
              f"states per epoch min/median/max = {counts.min()}/"
              f"{int(np.median(counts))}/{counts.max()}")
    else:
        y_global = y_raw
    print(f"target stats: mean {y_global.mean():.4g}  std {y_global.std():.4g}  "
          f"min {y_global.min():.4g}  max {y_global.max():.4g}")

    fold_models = [FoldModel(Xbase[tr], ytr, Xbase[va], args.alpha)
                   for (tr, va), ytr in zip(folds, fold_ytr)]
    pooled_yva = np.concatenate(fold_yva)
    sst = ((pooled_yva - pooled_yva.mean()) ** 2).sum()
    base_sse = sum(((fm.base_val_pred - yva) ** 2).sum()
                   for fm, yva in zip(fold_models, fold_yva))
    base_r2 = 1.0 - base_sse / sst
    print(f"base linear model ({len(names)} features, ridge alpha={args.alpha}, "
          f"{n_folds}-fold episode-grouped CV): R^2 = {base_r2:.4f}")

    t0 = time.time()
    sse, pear = screen_all(fold_models, folds, fold_yva, X01, y_global, descs,
                           args.inv_eps, args.chunk)
    r2 = 1.0 - sse / sst
    delta = r2 - base_r2
    print(f"screened {len(descs)} candidates in {time.time() - t0:.1f}s")

    order = np.argsort(-delta)
    print(f"\nTop {args.top_k} engineered features by delta-R^2 "
          f"(added alone to the base model):")
    hdr = f"{'rank':>4}  {'feature':<34} {'kind':<5} {'pearson_r':>9} " \
          f"{'delta_R2':>9} {'R2_with':>8}"
    print(hdr)
    print('-' * len(hdr))
    for rank, k in enumerate(order[:args.top_k], 1):
        print(f"{rank:>4}  {desc_name(descs[k], names):<34} {descs[k][0]:<5} "
              f"{pear[k]:>9.4f} {delta[k]:>9.5f} {r2[k]:>8.4f}")

    # ---- greedy forward selection over the strongest candidates ------------
    pool = [descs[k] for k in order[:args.pool]]
    selected: list[tuple] = []
    path = []
    cur_X = Xbase
    cur_r2 = base_r2
    while len(selected) < args.select and pool:
        fms = [FoldModel(cur_X[tr], ytr, cur_X[va], args.alpha)
               for (tr, va), ytr in zip(folds, fold_ytr)]
        cur_sse = sum(((fm.base_val_pred - yva) ** 2).sum()
                      for fm, yva in zip(fms, fold_yva))
        cur_r2 = 1.0 - cur_sse / sst
        p_sse, _ = screen_all(fms, folds, fold_yva, X01, y_global, pool,
                              args.inv_eps, args.chunk)
        p_r2 = 1.0 - p_sse / sst
        best = int(np.argmax(p_r2))
        gain = p_r2[best] - cur_r2
        if gain < args.min_gain:
            break
        chosen = pool.pop(best)
        selected.append(chosen)
        cur_X = np.column_stack(
            [cur_X, build_columns(X01, [chosen], args.inv_eps)])
        path.append((desc_name(chosen, names), gain, p_r2[best]))
        cur_r2 = p_r2[best]

    print(f"\nGreedy forward selection (pool = top {args.pool}, "
          f"stop at gain < {args.min_gain}):")
    print(f"  start: base R^2 = {base_r2:.4f}")
    for i, (nm, gain, r2c) in enumerate(path, 1):
        print(f"  +{i}: {nm:<34} gain {gain:+.5f}  ->  R^2 = {r2c:.4f}")
    if not path:
        print("  (no candidate cleared the minimum gain)")

    # ---- CSVs ---------------------------------------------------------------
    gtag = f"g{gamma}".replace('.', 'p')
    base_name = f"{tag}__{args.features}__{args.component}__{gtag}"
    if args.window:
        base_name += f'__w{args.window}'
    if args.advantage:
        base_name += '__adv'
    cand_csv = out_dir / f"{base_name}__candidates.csv"
    with open(cand_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'feature', 'kind', 'pearson_r', 'univar_r2',
                    'delta_r2', 'r2_with_base', 'base_r2'])
        for rank, k in enumerate(order, 1):
            w.writerow([rank, desc_name(descs[k], names), descs[k][0],
                        f"{pear[k]:.6f}", f"{pear[k] ** 2:.6f}",
                        f"{delta[k]:.6f}", f"{r2[k]:.6f}", f"{base_r2:.6f}"])
    sel_csv = out_dir / f"{base_name}__selection.csv"
    with open(sel_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'feature', 'gain', 'cumulative_r2'])
        w.writerow([0, '<base model>', '', f"{base_r2:.6f}"])
        for i, (nm, gain, r2c) in enumerate(path, 1):
            w.writerow([i, nm, f"{gain:.6f}", f"{r2c:.6f}"])
    print(f"\nwrote {cand_csv}")
    print(f"wrote {sel_csv}")


def main():
    ap = argparse.ArgumentParser(
        description="Engineered-feature screening for a linear PDS value function.")
    ap.add_argument('path', type=Path,
                    help="run dir, checkpoint dir, or buffer.pkl")
    ap.add_argument('--gamma', type=float, nargs='+', default=None,
                    help="discount rate(s) per epoch; default: the instance gamma")
    ap.add_argument('--features', choices=('agg', 'raw'), default='agg')
    ap.add_argument('--component', choices=('total', 'travel'), default='total')
    ap.add_argument('--include-direct-cost', action='store_true',
                    help="target G_t instead of the ADP convention G_t - c_t")
    ap.add_argument('--advantage', action='store_true',
                    help="predict the advantage vs the epoch-mean b(t) "
                         "(b estimated per fold from train episodes only)")
    ap.add_argument('--window', type=int, default=None,
                    help="n-step sliding window: truncate the future cost sum "
                         "to the next n steps (default: full horizon)")
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--alpha', type=float, default=1e-4,
                    help="ridge strength (lambda = alpha * n_train, z-scored X)")
    ap.add_argument('--inv-eps', type=float, default=0.1,
                    help="eps in 1/(f+eps) on the [0,1]-scaled feature")
    ap.add_argument('--max-episodes', type=int, default=300,
                    help="random cap on usable episodes (0 = use all)")
    ap.add_argument('--exclude-warmstart', action='store_true',
                    help="drop warmstart episodes (episode <= -1_000_000)")
    ap.add_argument('--top-k', type=int, default=20)
    ap.add_argument('--pool', type=int, default=300,
                    help="candidate pool size for greedy forward selection")
    ap.add_argument('--select', type=int, default=10,
                    help="max features added by greedy selection")
    ap.add_argument('--min-gain', type=float, default=1e-4)
    ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, default=_ROOT / 'results' / 'feature_analysis')
    args = ap.parse_args()

    buf_path = resolve_buffer_path(args.path)
    tag = run_tag(buf_path)
    print(f"buffer: {buf_path}")
    print(f"loading pickle ({buf_path.stat().st_size / 1e6:.0f} MB)...")
    t0 = time.time()
    with open(buf_path, 'rb') as f:
        transitions = pickle.load(f)
    print(f"loaded {len(transitions)} transitions in {time.time() - t0:.1f}s")

    if args.exclude_warmstart:
        n0 = len(transitions)
        transitions = [tr for tr in transitions
                       if getattr(tr, 'episode', -1) > -1_000_000]
        print(f"dropped {n0 - len(transitions)} warmstart transitions")

    groups = group_episodes(transitions)
    n_ws = sum(1 for k in groups if k <= -1_000_000)
    blocks = []
    n_dropped = 0
    for g in groups.values():
        tail = salvage_tail(g)
        if tail is None or len(tail) < 2:
            n_dropped += 1
        else:
            blocks.append(tail)
    n_tail = sum(len(b) for b in blocks)
    print(f"episodes: {len(groups)} groups ({n_ws} warmstart) -> "
          f"{len(blocks)} usable contiguous tails ({n_tail} transitions), "
          f"{n_dropped} groups unusable (no terminal / too fragmented)")
    if not blocks:
        sys.exit("No usable episodes — buffer has no complete episode tails.")

    if args.max_episodes and len(blocks) > args.max_episodes:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(len(blocks), size=args.max_episodes, replace=False)
        blocks = [blocks[i] for i in sorted(keep)]
        print(f"subsampled to {len(blocks)} episodes "
              f"({sum(len(b) for b in blocks)} transitions)")
    del transitions, groups

    # Eviction bias diagnostic: knockout/lowest_error strategies punch holes
    # mid-episode, so surviving tails over-represent late-episode states.
    t_used = np.array([tr.post_state.t for b in blocks for tr in b], dtype=float)
    lens = np.array([len(b) for b in blocks])
    print(f"epoch coverage of used transitions: t in [{t_used.min():.0f}, "
          f"{t_used.max():.0f}], median {np.median(t_used):.0f} | "
          f"tail lengths: median {np.median(lens):.0f}, max {lens.max()}")

    instance = resolve_instance(buf_path)
    gammas = args.gamma
    if gammas is None:
        if instance is None or 'gamma' not in instance:
            sys.exit("Could not resolve the instance gamma from config.json — "
                     "pass --gamma explicitly.")
        gammas = [float(instance['gamma'])]
        print(f"using instance gamma = {gammas[0]} (per epoch)")

    names, Xbase = build_base_features(blocks, args.features, instance)
    # Min-max scale to [0,1]; drop constants. See module docstring on scaling.
    lo, hi = Xbase.min(0), Xbase.max(0)
    keep = (hi - lo) > 1e-12
    if not keep.all():
        dropped = [n for n, k in zip(names, keep) if not k]
        print(f"dropping {len(dropped)} constant feature(s): {dropped}")
        names = [n for n, k in zip(names, keep) if k]
        Xbase = Xbase[:, keep]
        lo, hi = lo[keep], hi[keep]
    X01 = (Xbase - lo) / (hi - lo)
    descs = make_candidate_descs(names, X01)
    print(f"{len(names)} base features -> {len(descs)} engineered candidates "
          f"({sum(1 for d in descs if d[0] == 'sq')} sq, "
          f"{sum(1 for d in descs if d[0] == 'inv')} inv, "
          f"{sum(1 for d in descs if d[0] == 'int')} interactions)")

    # Diagnostic vector: stored future-only returns, where present.
    mc = np.concatenate([[float(getattr(tr, 'mc_return', 0.0))
                          - float(tr.cost) for tr in b] for b in blocks])
    mc_stored = mc if np.any(mc != 0) else None

    args.out.mkdir(parents=True, exist_ok=True)
    for gamma in gammas:
        analyse(gamma, blocks, names, X01, X01, descs, args, args.out, tag,
                mc_stored)


if __name__ == '__main__':
    main()
