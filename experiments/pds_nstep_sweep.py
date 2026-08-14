"""n-step-window study on the PDS buffer targets (gamma fixed at the instance's).

Companion to ``pds_gamma_sweep.py``. The target is the discounted cost over a
sliding window of the next n steps,

    y_t(n) = sum_{j=1..n} gamma^j c_{t+j}        (truncated at the terminal),

with gamma held at the environment's per-epoch discount rate. Two questions:

  1. What does the epoch-mean windowed cost b_n(t) look like over t for
     different n?  -> left panel + CSV.
  2. Which n maximises the episode-grouped CV R^2 of the linear
     (aggregate-feature) model on the ADVANTAGE target y - b_n(t)?
     Coarse geometric sweep over n, then an exhaustive integer scan inside the
     bracket around the best sweep point (n is a lattice — with millisecond
     evaluations this dominates golden-section, and under the unimodality
     assumption it is exact).  -> right panel + CSV.

The dataset is the same terminal-anchored episode tails as the previous
analyses, so results are directly comparable across n and with the
full-return runs (n = max window length reproduces them).

Usage (from the repo root):
  python experiments/pds_nstep_sweep.py results/exp0/sf20_adp2_ctrl_emptyinit
      [--grid 1 2 3 4 6 8 ...] [--curve-ns 1 4 8 16 64] [--gamma 0.97]
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from experiments.pds_feature_analysis import (  # noqa: E402
    FoldModel, build_base_features, epoch_baseline, episode_costs,
    group_episodes, grouped_folds, resolve_buffer_path, resolve_instance,
    run_tag, salvage_tail)


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

class NStepObjective:
    """R^2 of the base linear model as a function of the window length n.

    Windowed targets come from per-block discounted prefix sums:
        y_i(n) = (P[min(i+n, L-1)] - P[i]) / gamma^i,   P = cumsum(gamma^j c_j),
    so every evaluation is O(total transitions). Returns are cached per n.
    """

    def __init__(self, blocks, X01, t_arr, folds, alpha, gamma):
        self.gamma = gamma
        self._prefix = []
        for b in blocks:
            c = episode_costs(b, 'total')
            j = np.arange(len(c))
            self._prefix.append((np.cumsum(gamma ** j * c), gamma ** j))
        self.X01 = X01
        self.t_arr = t_arr
        self.folds = folds
        self.alpha = alpha
        self.cache: dict[int, tuple[float, float]] = {}
        self.log: list[tuple[int, float, float, str]] = []

    def targets(self, n: int) -> np.ndarray:
        outs = []
        for P, g_pow in self._prefix:
            L = len(P)
            i = np.arange(L)
            m = np.minimum(i + n, L - 1)
            outs.append((P[m] - P[i]) / g_pow)
        return np.concatenate(outs)

    def _pooled_r2(self, fold_ytr, fold_yva) -> float:
        preds, yvas = [], []
        for (tr, va), ytr, yva in zip(self.folds, fold_ytr, fold_yva):
            fm = FoldModel(self.X01[tr], ytr, self.X01[va], self.alpha)
            preds.append(fm.base_val_pred)
            yvas.append(yva)
        pred = np.concatenate(preds)
        yva = np.concatenate(yvas)
        sst = ((yva - yva.mean()) ** 2).sum()
        return 1.0 - ((pred - yva) ** 2).sum() / sst

    def __call__(self, n: int, phase: str = 'refine') -> float:
        n = int(n)
        if n in self.cache:
            return self.cache[n][0]
        y = self.targets(n)
        adv_tr, adv_va, raw_tr, raw_va = [], [], [], []
        for tr, va in self.folds:
            b = epoch_baseline(self.t_arr[tr], y[tr])
            adv_tr.append(y[tr] - b(self.t_arr[tr]))
            adv_va.append(y[va] - b(self.t_arr[va]))
            raw_tr.append(y[tr])
            raw_va.append(y[va])
        adv_r2 = self._pooled_r2(adv_tr, adv_va)
        plain_r2 = self._pooled_r2(raw_tr, raw_va)
        self.cache[n] = (adv_r2, plain_r2)
        self.log.append((n, adv_r2, plain_r2, phase))
        print(f"  f(n={n:3d}) = {adv_r2:.4f} (advantage)   "
              f"[plain {plain_r2:.4f}]  ({phase})")
        return adv_r2


# ---------------------------------------------------------------------------
# Figure (same chrome as pds_gamma_sweep)
# ---------------------------------------------------------------------------

INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SURFACE = '#fcfcfb'
BLUE_RAMP = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0d366b']
SERIES1 = '#2a78d6'
SERIES2 = '#eb6834'


def make_figure(curves, obj_log, n_star, r2_star, gamma, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.grid(axis='y', color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)

    # ---- panel 1: b_n(t) per window length -------------------------------
    n_curves = len(curves)
    ramp = BLUE_RAMP[-n_curves:] if n_curves <= len(BLUE_RAMP) else BLUE_RAMP
    for (n, ts, means, is_star), color in zip(curves, ramp):
        lw = 2.6 if is_star else 1.8
        label = f"n = {n}" + (" (n*)" if is_star else "")
        ax1.plot(ts, means / 1e9, color=color, linewidth=lw, label=label)
    ax1.set_xlabel('epoch t', color=INK2, fontsize=9.5)
    ax1.set_ylabel(f'mean windowed cost b_n(t)  [€ billion, γ = {gamma:g}]',
                   color=INK2, fontsize=9.5)
    ax1.set_title('Epoch-mean n-step future cost by window length',
                  color=INK, fontsize=11, loc='left', pad=10)
    leg = ax1.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    for line in leg.get_lines():
        line.set_linewidth(3)

    # ---- panel 2: R^2 vs n (log x) ---------------------------------------
    log = sorted(obj_log)
    n_all = np.array([e[0] for e in log])
    adv = np.array([e[1] for e in log])
    plain = np.array([e[2] for e in log])
    sweep = np.array([e[3] == 'sweep' for e in log])

    ax2.plot(n_all, plain, color=SERIES2, linewidth=1.8, alpha=0.9,
             label='plain target R²')
    ax2.plot(n_all, adv, color=SERIES1, linewidth=2.0,
             label='advantage target R²')
    ax2.plot(n_all[sweep], adv[sweep], 'o', color=SERIES1, markersize=5,
             label='coarse sweep')
    ax2.plot(n_all[~sweep], adv[~sweep], 'D', color=SERIES1, markersize=3.5,
             markerfacecolor=SURFACE, label='bracket scan')
    ax2.plot([n_star], [r2_star], 'o', color=SERIES1, markersize=9,
             markerfacecolor='none', markeredgewidth=2)
    ax2.annotate(f"n* = {n_star}\nR² = {r2_star:.4f}",
                 xy=(n_star, r2_star), xytext=(10, -14),
                 textcoords='offset points', fontsize=9, color=INK)
    ax2.set_xscale('log', base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax2.get_xaxis().set_major_formatter('{x:.0f}')
    ax2.set_xlabel('window length n (epochs, log scale)', color=INK2,
                   fontsize=9.5)
    ax2.set_ylabel('episode-grouped CV R²', color=INK2, fontsize=9.5)
    ax2.set_title(f'Linear-model R² vs window length (γ = {gamma:g})',
                  color=INK, fontsize=11, loc='left', pad=10)
    ax2.legend(frameon=False, fontsize=8.5, labelcolor=INK2)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_png, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="n-step-window sweep on PDS buffer targets.")
    ap.add_argument('path', type=Path)
    ap.add_argument('--grid', type=int, nargs='+',
                    default=[1, 2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90,
                             128, 159])
    ap.add_argument('--curve-ns', type=int, nargs='+',
                    default=[1, 4, 16, 64, 159])
    ap.add_argument('--gamma', type=float, default=None,
                    help="per-epoch discount; default: the instance gamma")
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--alpha', type=float, default=1e-4)
    ap.add_argument('--max-episodes', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path,
                    default=_ROOT / 'results' / 'feature_analysis')
    args = ap.parse_args()

    buf_path = resolve_buffer_path(args.path)
    tag = run_tag(buf_path)
    print(f"buffer: {buf_path}")
    t0 = time.time()
    with open(buf_path, 'rb') as f:
        transitions = pickle.load(f)
    print(f"loaded {len(transitions)} transitions in {time.time() - t0:.1f}s")
    blocks = [b for g in group_episodes(transitions).values()
              if (b := salvage_tail(g)) is not None and len(b) >= 2]
    print(f"{len(blocks)} usable episode tails "
          f"({sum(len(b) for b in blocks)} transitions)")
    if args.max_episodes and len(blocks) > args.max_episodes:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(len(blocks), size=args.max_episodes, replace=False)
        blocks = [blocks[i] for i in sorted(keep)]
    del transitions

    instance = resolve_instance(buf_path)
    gamma = args.gamma
    if gamma is None:
        if instance is None or 'gamma' not in instance:
            sys.exit("Could not resolve the instance gamma — pass --gamma.")
        gamma = float(instance['gamma'])
    print(f"gamma = {gamma} (per epoch)")

    names, Xbase = build_base_features(blocks, 'agg', instance)
    lo, hi = Xbase.min(0), Xbase.max(0)
    keep = (hi - lo) > 1e-12
    X01 = (Xbase[:, keep] - lo[keep]) / (hi[keep] - lo[keep])
    t_arr = np.array([float(tr.post_state.t) for b in blocks for tr in b])
    folds = grouped_folds([len(b) for b in blocks],
                          min(args.folds, len(blocks)), args.seed)
    obj = NStepObjective(blocks, X01, t_arr, folds, args.alpha, gamma)

    max_len = max(len(b) for b in blocks)
    grid = sorted({n for n in args.grid if 1 <= n <= max_len})

    # ---- coarse sweep ------------------------------------------------------
    print(f"\ncoarse sweep over n in {grid} "
          f"(advantage-target base-model R^2, {len(names)} agg features):")
    for n in grid:
        obj(n, phase='sweep')
    sweep_vals = [obj.cache[n][0] for n in grid]
    i = int(np.argmax(sweep_vals))
    lo_n = grid[i - 1] + 1 if i > 0 else 1
    hi_n = grid[i + 1] - 1 if i < len(grid) - 1 else grid[-1]
    print(f"best sweep point: n = {grid[i]} (R^2 = {sweep_vals[i]:.4f}); "
          f"scanning integers in [{lo_n}, {hi_n}]")

    # ---- exhaustive integer scan inside the bracket ------------------------
    for n in range(lo_n, hi_n + 1):
        obj(n, phase='refine')
    n_star = max(obj.cache, key=lambda n: obj.cache[n][0])
    r2_star, plain_at_star = obj.cache[n_star]
    print(f"\nn* = {n_star}  advantage R^2 = {r2_star:.4f}  "
          f"(plain-target R^2 there: {plain_at_star:.4f})")

    # ---- b_n(t) curves -----------------------------------------------------
    curve_ns = sorted({n for n in args.curve_ns if 1 <= n <= max_len}
                      | {n_star})
    curves = []
    for n in curve_ns:
        y = obj.targets(n)
        ts = np.unique(t_arr)
        means = epoch_baseline(t_arr, y)(ts)
        curves.append((n, ts, means, n == n_star))

    # ---- outputs -----------------------------------------------------------
    args.out.mkdir(parents=True, exist_ok=True)
    evals_csv = args.out / f"{tag}__nstep_sweep.csv"
    with open(evals_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'advantage_r2', 'plain_r2', 'phase'])
        for n, adv, plain, phase in sorted(obj.log):
            w.writerow([n, f"{adv:.6f}", f"{plain:.6f}", phase])
    curves_csv = args.out / f"{tag}__bnt_curves.csv"
    with open(curves_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 't', 'mean_windowed_cost'])
        for n, ts, means, _ in curves:
            for tt, mm in zip(ts, means):
                w.writerow([n, int(tt), f"{mm:.6g}"])
    out_png = args.out / f"{tag}__nstep_sweep.png"
    make_figure(curves, obj.log, n_star, r2_star, gamma, out_png)
    print(f"\nwrote {evals_csv}")
    print(f"wrote {curves_csv}")
    print(f"wrote {out_png}")


if __name__ == '__main__':
    main()
