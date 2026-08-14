"""Discount-factor study on the PDS buffer targets.

Companion to ``pds_feature_analysis.py`` (same data pipeline, imported from
there). Two questions:

  1. What does the epoch-mean future discounted cost b(t) look like over t for
     different discount factors gamma?  -> left panel of the figure + CSV.
  2. Which gamma maximises the episode-grouped CV R^2 of the linear
     (aggregate-feature) model on the ADVANTAGE target y - b(t)?  Assuming R^2
     is ~unimodal in gamma: coarse grid sweep to bracket the optimum, then
     golden-section search inside the bracket.  -> right panel + CSV.

The plain (non-advantage) R^2 is recorded at every evaluated gamma for
context: it is dominated by the b(t) time trend and rises monotonically with
gamma, which is exactly why the advantage R^2 is the meaningful objective.

Usage (from the repo root):
  python experiments/pds_gamma_sweep.py results/exp0/sf20_adp2_ctrl_emptyinit
      [--grid 0.3 0.4 ... ] [--tol 5e-4] [--curve-gammas 0.8 0.9 0.95 0.97 0.99]

Outputs under results/feature_analysis/: <tag>__gamma_sweep.png / .csv and
<tag>__bt_curves.csv.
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
    FoldModel, build_base_features, discounted_targets, epoch_baseline,
    episode_costs, group_episodes, grouped_folds, resolve_buffer_path,
    resolve_instance, run_tag, salvage_tail)

GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0          # 0.618...


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

class GammaObjective:
    """R^2 of the base linear model as a function of gamma, with caching.

    Fold split, features and ridge strength are fixed; only the target moves
    with gamma. Returns (advantage_r2, plain_r2).
    """

    def __init__(self, blocks, X01, t_arr, folds, alpha):
        self.costs = [episode_costs(b, 'total') for b in blocks]
        self.X01 = X01
        self.t_arr = t_arr
        self.folds = folds
        self.alpha = alpha
        self.cache: dict[float, tuple[float, float]] = {}
        self.log: list[tuple[float, float, float, str]] = []

    def targets(self, gamma: float) -> np.ndarray:
        return np.concatenate([
            discounted_targets(c, gamma, include_direct=False)
            for c in self.costs])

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

    def __call__(self, gamma: float, phase: str = 'gss') -> float:
        gamma = round(float(gamma), 6)
        if gamma in self.cache:
            return self.cache[gamma][0]
        y = self.targets(gamma)
        adv_tr, adv_va, raw_tr, raw_va = [], [], [], []
        for tr, va in self.folds:
            b = epoch_baseline(self.t_arr[tr], y[tr])
            adv_tr.append(y[tr] - b(self.t_arr[tr]))
            adv_va.append(y[va] - b(self.t_arr[va]))
            raw_tr.append(y[tr])
            raw_va.append(y[va])
        adv_r2 = self._pooled_r2(adv_tr, adv_va)
        plain_r2 = self._pooled_r2(raw_tr, raw_va)
        self.cache[gamma] = (adv_r2, plain_r2)
        self.log.append((gamma, adv_r2, plain_r2, phase))
        print(f"  f({gamma:.4f}) = {adv_r2:.4f} (advantage)   "
              f"[plain {plain_r2:.4f}]  ({phase})")
        return adv_r2


def golden_section_max(f, a: float, b: float, tol: float) -> float:
    """Golden-section search for the maximum of unimodal f on [a, b]."""
    c = b - GOLDEN * (b - a)
    d = a + GOLDEN * (b - a)
    fc, fd = f(c), f(d)
    while (b - a) > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - GOLDEN * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + GOLDEN * (b - a)
            fd = f(d)
    return (a + b) / 2.0


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

INK = '#0b0b0b'
INK2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'
SURFACE = '#fcfcfb'
# Ordinal steps of the sequential blue ramp (light surface, floor step 250);
# assigned light -> dark with increasing gamma.
BLUE_RAMP = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281', '#0d366b']
SERIES1 = '#2a78d6'   # categorical slot 1 (advantage R^2)
SERIES2 = '#eb6834'   # categorical slot 2 (plain R^2)


def make_figure(curves, obj_log, gamma_star, r2_star, out_png):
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

    # ---- panel 1: b(t) per gamma -----------------------------------------
    n = len(curves)
    ramp = BLUE_RAMP[-n:] if n <= len(BLUE_RAMP) else BLUE_RAMP
    for (gamma, ts, means, is_star), color in zip(curves, ramp):
        lw = 2.6 if is_star else 1.8
        label = f"γ = {gamma:g}" + (" (γ*)" if is_star else "")
        ax1.plot(ts, means / 1e9, color=color, linewidth=lw, label=label)
    ax1.set_xlabel('epoch t', color=INK2, fontsize=9.5)
    ax1.set_ylabel('mean future discounted cost b(t)  [€ billion]',
                   color=INK2, fontsize=9.5)
    ax1.set_title('Epoch-mean future cost b(t) by discount factor',
                  color=INK, fontsize=11, loc='left', pad=10)
    leg = ax1.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    for line in leg.get_lines():
        line.set_linewidth(3)

    # ---- panel 2: R^2 vs gamma -------------------------------------------
    log = sorted(obj_log)
    g_all = np.array([e[0] for e in log])
    adv = np.array([e[1] for e in log])
    plain = np.array([e[2] for e in log])
    phase = [e[3] for e in log]

    ax2.plot(g_all, plain, color=SERIES2, linewidth=1.8, alpha=0.9,
             label='plain target R²')
    ax2.plot(g_all, adv, color=SERIES1, linewidth=2.0,
             label='advantage target R²')
    sweep = np.array([p == 'sweep' for p in phase])
    ax2.plot(g_all[sweep], adv[sweep], 'o', color=SERIES1, markersize=5,
             label='coarse sweep')
    ax2.plot(g_all[~sweep], adv[~sweep], 'D', color=SERIES1, markersize=3.5,
             markerfacecolor=SURFACE, label='golden-section')
    ax2.plot([gamma_star], [r2_star], 'o', color=SERIES1, markersize=9,
             markerfacecolor='none', markeredgewidth=2)
    ax2.annotate(f"γ* = {gamma_star:.4f}\nR² = {r2_star:.4f}",
                 xy=(gamma_star, r2_star), xytext=(12, -6),
                 textcoords='offset points', fontsize=9, color=INK)
    ax2.set_xlabel('discount factor γ (per epoch)', color=INK2, fontsize=9.5)
    ax2.set_ylabel('episode-grouped CV R²', color=INK2, fontsize=9.5)
    ax2.set_title('Linear-model R² vs discount factor',
                  color=INK, fontsize=11, loc='left', pad=10)
    ax2.legend(frameon=False, fontsize=8.5, labelcolor=INK2)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_png, facecolor=SURFACE, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Gamma sweep on PDS buffer targets.")
    ap.add_argument('path', type=Path)
    ap.add_argument('--grid', type=float, nargs='+',
                    default=[0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85,
                             0.90, 0.95, 0.97, 0.99])
    ap.add_argument('--curve-gammas', type=float, nargs='+',
                    default=[0.80, 0.90, 0.95, 0.97, 0.99])
    ap.add_argument('--tol', type=float, default=5e-4)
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
    names, Xbase = build_base_features(blocks, 'agg', instance)
    lo, hi = Xbase.min(0), Xbase.max(0)
    keep = (hi - lo) > 1e-12
    X01 = (Xbase[:, keep] - lo[keep]) / (hi[keep] - lo[keep])
    t_arr = np.array([float(tr.post_state.t) for b in blocks for tr in b])
    folds = grouped_folds([len(b) for b in blocks],
                          min(args.folds, len(blocks)), args.seed)
    obj = GammaObjective(blocks, X01, t_arr, folds, args.alpha)

    # ---- coarse sweep ------------------------------------------------------
    grid = sorted(args.grid)
    print(f"\ncoarse sweep over {len(grid)} gammas "
          f"(advantage-target base-model R^2, {len(names)} agg features):")
    for g in grid:
        obj(g, phase='sweep')
    sweep_vals = [obj.cache[round(g, 6)][0] for g in grid]
    i = int(np.argmax(sweep_vals))
    a = grid[i - 1] if i > 0 else max(0.02, 2 * grid[0] - grid[1])
    b = grid[i + 1] if i < len(grid) - 1 else min(0.999,
                                                  2 * grid[-1] - grid[-2])
    print(f"best sweep point: gamma = {grid[i]} (R^2 = {sweep_vals[i]:.4f}); "
          f"bracket = [{a}, {b}]")

    # ---- golden-section refinement ----------------------------------------
    print(f"golden-section search on [{a}, {b}] to tol {args.tol}:")
    gamma_star = golden_section_max(obj, a, b, args.tol)
    r2_star = obj(gamma_star, phase='final')
    _, plain_at_star = obj.cache[round(gamma_star, 6)]
    print(f"\ngamma* = {gamma_star:.4f}  advantage R^2 = {r2_star:.4f}  "
          f"(plain-target R^2 there: {plain_at_star:.4f})")

    # ---- b(t) curves -------------------------------------------------------
    curve_gammas = sorted(set(args.curve_gammas) | {round(gamma_star, 4)})
    curves = []
    for g in curve_gammas:
        y = obj.targets(g)
        ts = np.unique(t_arr)
        means = epoch_baseline(t_arr, y)(ts)
        curves.append((g, ts, means, abs(g - gamma_star) < 5e-4))

    # ---- outputs -----------------------------------------------------------
    args.out.mkdir(parents=True, exist_ok=True)
    evals_csv = args.out / f"{tag}__gamma_sweep.csv"
    with open(evals_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['gamma', 'advantage_r2', 'plain_r2', 'phase'])
        for g, adv, plain, phase in sorted(obj.log):
            w.writerow([f"{g:.6f}", f"{adv:.6f}", f"{plain:.6f}", phase])
    curves_csv = args.out / f"{tag}__bt_curves.csv"
    with open(curves_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['gamma', 't', 'mean_future_cost'])
        for g, ts, means, _ in curves:
            for tt, mm in zip(ts, means):
                w.writerow([f"{g:g}", int(tt), f"{mm:.6g}"])
    out_png = args.out / f"{tag}__gamma_sweep.png"
    make_figure(curves, obj.log, gamma_star, r2_star, out_png)
    print(f"\nwrote {evals_csv}")
    print(f"wrote {curves_csv}")
    print(f"wrote {out_png}")


if __name__ == '__main__':
    main()
