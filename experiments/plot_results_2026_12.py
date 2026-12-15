"""Figures of the decision-#35 results (2026-12-15): Experiment 1 (SF20g, SF38g) and Experiment 2 (Bcn20), the duration
runs and the Bcn40/80 d_init screens. Reads only processed outputs under results/; writes one PNG per figure (dpi 200)
and figures.json (the numbers behind each figure) into RL Paper/notes/figures_2026-12-15/.

  python -P experiments/plot_results_2026_12.py [--out DIR]

Inputs: results/{exp1_sf,exp2_bcn20,exp2_dur}/ (PPO runs, seed_level_*.csv, summary_selected.csv), results/sfg and
results/bcnmixed20g (floors + tuned heuristics), results/*_untuned (SafeReactive), results/_screen (Bcn40/80 screens),
the Bcn20 screen in RL Paper notes/bcn_gamma_2026-11-12/data/screen_bgm20.json.gz. Selected policy = decision #14
(validation-selected snapshot, or the final agent when it won). Only randomness: dot jitter, numpy seed 0.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                                         # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                                   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / 'results'
DOCS = ROOT.parent.parent
OUT_DEFAULT = DOCS / 'Papers' / 'RL Paper' / 'notes' / 'figures_2026-12-15'
SCREEN20 = DOCS / 'Papers' / 'RL Paper' / 'notes' / 'bcn_gamma_2026-11-12' / 'data' / 'screen_bgm20.json.gz'
sys.path.insert(0, str(ROOT))

INST = [  # (instance, label, namespace, reference namespace for floor + heuristics)
    ('sf20g', 'SF20g', 'exp1_sf', 'sfg'),
    ('sf38g', 'SF38g', 'exp1_sf', 'sfg'),
    ('bcnmixed20g', 'Bcn20', 'exp2_bcn20', 'bcnmixed20g'),
]
ARMS = ['T', 'PERASSET_T', 'DECOMP_T', 'PADC_T', 'PERASSET_CO_T', 'PADC_CO_T', 'PADC_ALL_T']
COL = {'T': '#257de0', 'PERASSET_T': '#f47230', 'DECOMP_T': '#00b894', 'PADC_T': '#f2a600',
       'PERASSET_CO_T': '#ee7fac', 'PADC_CO_T': '#008a17', 'PADC_ALL_T': '#6a4ce2'}
HEUR_C, FLOOR_C, SAFE_C = '#4d4d4d', '#000000', '#9c9c9c'
SEEDS = (42, 43, 44, 45, 46)
FACTORIAL = {('flat', 'joint'): 'T', ('flat', 'per-asset'): 'DECOMP_T', ('per-asset', 'joint'): 'PERASSET_T',
             ('per-asset', 'per-asset'): 'PADC_T', ('per-asset + gate', 'joint'): 'PERASSET_CO_T',
             ('per-asset + gate', 'per-asset'): 'PADC_CO_T'}
RNG = np.random.default_rng(0)
FIG = {}          # key numbers per figure -> figures.json

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9, 'axes.titlesize': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': 0.6,
                     'axes.edgecolor': '#c2c2c2', 'axes.axisbelow': True, 'figure.facecolor': 'white',
                     'savefig.facecolor': 'white', 'legend.frameon': False, 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.labelcolor': '#333333'})


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------

def rows(p: Path) -> list[dict]:
    return list(csv.DictReader(io.open(p, newline='')))


def gamma_of(inst: str) -> float:
    d = json.loads((ROOT / 'instances' / f'instance_{inst}.json').read_text())
    return float(d.get('gamma', 0.97)) ** float(d.get('dt', 0.5))


def selected_summary(rd: Path) -> Path:
    sel = json.loads((rd / 'selected.json').read_text())
    p = rd / 'posthoc_eval_selected' / 'eval_summary.csv'
    if sel.get('tag') == 'final_val' or not p.exists():
        p = rd / 'posthoc_eval' / 'eval_summary.csv'
    return p


def ppo_episodes(rd: Path) -> dict:
    """Per-episode discounted cost and components of a run's selected policy (episode -> array of 4)."""
    out = {}
    for r in rows(selected_summary(rd)):
        out[int(r['episode'])] = np.array([float(r[k]) for k in ('disc_cost', 'c_travel', 'c_maint', 'c_risk')])
    return out


def trace_episodes(path: Path, gamma: float) -> dict:
    """Per-episode discounted cost and components from a per-step eval_episodes.csv (heuristics, floors)."""
    acc: dict[int, np.ndarray] = {}
    count: dict[int, int] = {}
    tmax = 0
    with io.open(path, newline='') as f:
        rd = csv.reader(f)
        h = next(rd)
        ie, it, ic, itr, im, ir = (h.index(k) for k in ('episode', 't', 'cost', 'c_travel', 'c_maint', 'c_risk'))
        for row in rd:
            e, t = int(row[ie]), int(row[it])
            w = gamma ** t
            v = w * np.array([float(row[ic]), float(row[itr]), float(row[im]), float(row[ir])])
            acc[e] = acc.get(e, 0) + v
            count[e] = count.get(e, 0) + 1
            tmax = max(tmax, t)
    return {e: v for e, v in acc.items() if count[e] == tmax + 1}      # complete episodes only


def mean_profile(eps: list[dict]) -> dict:
    keys = sorted(set.intersection(*(set(e) for e in eps)))
    return {k: np.mean([e[k] for e in eps], axis=0) for k in keys}


class Inst:
    def __init__(self, inst, label, ns, ref):
        self.inst, self.label, self.ns, self.ref = inst, label, ns, ref
        g = gamma_of(inst)
        bh = json.loads((R / ref / 'best_heuristic.json').read_text())[inst]
        self.heur_name = bh['heuristic']
        self.heur = trace_episodes(ROOT / bh['run_dir'] / 'eval_episodes.csv', g)
        self.heur_val = float(bh['val_mean'])
        self.floor = trace_episodes(R / ref / f'{inst}_clairvoyant' / 'eval_episodes.csv', g)
        sr = R / f'{ref}_untuned' / f'{inst}_safereactive' / 'eval_episodes.csv'
        self.safe = trace_episodes(sr, g) if sr.exists() else None
        self.floor_mean = float(np.mean([v[0] for v in self.floor.values()]))
        self.heur_mean = float(np.mean([v[0] for v in self.heur.values()]))
        self.safe_mean = float(np.mean([v[0] for v in self.safe.values()])) if self.safe else None
        self.arms = [a for a in ARMS if (R / ns / f'{inst}_{a}_s42').is_dir()]
        self.runs = {a: {s: R / ns / f'{inst}_{a}_s{s}' for s in SEEDS} for a in self.arms}
        self.eps = {a: {s: ppo_episodes(rd) for s, rd in d.items()} for a, d in self.runs.items()}
        self.seedlevel = {r['arm']: r for r in rows(R / ns / f'seed_level_{inst}.csv')}
        self.summary = {r['arm']: r for r in rows(R / ns / 'summary_selected.csv') if r['instance'] == inst}
        self.refsum = {r['arm']: r for r in rows(R / ref / 'summary_selected.csv') if r['instance'] == inst}

    def seed_means(self, arm):
        return np.array([np.mean([v[0] for v in self.eps[arm][s].values()]) for s in SEEDS])


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def ref_lines(ax, I, norm=True, label=True):
    f = I.floor_mean if norm else 1.0
    ax.axhline(I.floor_mean / f, color=FLOOR_C, lw=1.5, label='DP floor' if label else None, zorder=1)
    ax.axhline(I.heur_mean / f, color=HEUR_C, lw=1.5, ls='--', label=f'best heuristic' if label else None, zorder=1)
    if I.safe_mean:
        ax.axhline(I.safe_mean / f, color=SAFE_C, lw=1.5, ls=':', label='SafeReactive' if label else None, zorder=1)


def short(a):
    return a.replace('_T', '').replace('PERASSET', 'PA').replace('PADC', 'PADC')


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------

def f1_benchmark(II):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    out = {}
    for ax, I in zip(axs, II):
        out[I.label] = {'floor_B': I.floor_mean / 1e9, 'heuristic': I.heur_name, 'heuristic_x_floor': I.heur_mean / I.floor_mean,
                        'safereactive_x_floor': (I.safe_mean / I.floor_mean) if I.safe_mean else None, 'arms': {}}
        ref_lines(ax, I, label=(I is II[0]))
        for k, a in enumerate(I.arms):
            sm = I.seed_means(a) / I.floor_mean
            lo, hi = ci95(sm)
            ax.scatter(k + RNG.uniform(-0.12, 0.12, len(sm)), sm, s=14, color=COL[a], alpha=0.55, lw=0, zorder=3)
            ax.errorbar(k + 0.28, sm.mean(), yerr=[[sm.mean() - lo], [hi - sm.mean()]], fmt='o', ms=5, color=COL[a],
                        capsize=3, lw=1.5, zorder=4)
            out[I.label]['arms'][a] = {'mean_x_floor': round(sm.mean(), 3), 'ci95': [round(lo, 3), round(hi, 3)],
                                       'pct_vs_heuristic': round(float(I.seedlevel[a]['pct_vs_heur']), 1),
                                       'seeds_better': int(I.seedlevel[a]['n_seeds_better'])}
        ax.set_xticks(range(len(I.arms)), I.arms, rotation=40, ha='right')
        ax.set_title(f'{I.label}  (heuristic: {I.heur_name})')
        ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('expected discounted cost / DP floor')
    axs[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Main benchmark: test cost of the selected policies (dots = 5 seeds, bar = mean with 95 % t-CI)', y=1.02)
    save(fig, 'F01_benchmark')
    FIG['F01_benchmark'] = out


def f2_factorial(II):
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), gridspec_kw={'wspace': 0.08})
    cmap = LinearSegmentedColormap.from_list('div', ['#1757ac', '#efefef', '#c02f30'])
    vals = {I.label: {a: float(I.seedlevel[a]['pct_vs_heur']) for a in FACTORIAL.values()} for I in II}
    lim = max(abs(v) for d in vals.values() for v in d.values())
    actors, critics = ['flat', 'per-asset', 'per-asset + gate'], ['joint', 'per-asset']
    for ax, I in zip(axs, II):
        M = np.array([[vals[I.label][FACTORIAL[(r, c)]] for c in critics] for r in actors])
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
        for i, r in enumerate(actors):
            for j, c in enumerate(critics):
                a = FACTORIAL[(r, c)]
                v = M[i, j]
                ax.text(j, i, f'{a}\n{v:+.1f} %\n{I.seedlevel[a]["n_seeds_better"]}/5 better', ha='center', va='center',
                        fontsize=8, color='white' if abs(v) > 0.55 * lim else '#191919')
        ax.set_xticks(range(2), [f'{c} critic' for c in critics])
        ax.set_yticks(range(3), [f'{r} actor' for r in actors] if I is II[0] else [])
        ax.grid(False)
        ax.set_title(I.label)
    cb = fig.colorbar(im, ax=axs, shrink=0.85)
    cb.set_label('% vs best tuned heuristic (negative = cheaper)')
    fig.suptitle('Actor x critic factorial: cost of the selected policy vs the best tuned heuristic', y=1.03)
    save(fig, 'F02_factorial')
    FIG['F02_factorial'] = vals


def f3_paired(II):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    out = {}
    for ax, I in zip(axs, II):
        means = {a: I.seed_means(a).mean() for a in I.arms if a != 'PADC_CO_T'}
        other = min(means, key=means.get)
        data, labels, cols = [], [], []
        for a in ('PADC_CO_T', other):
            prof = mean_profile([I.eps[a][s] for s in SEEDS])
            keys = sorted(set(prof) & set(I.heur))
            d = np.array([(prof[k][0] - I.heur[k][0]) / I.heur[k][0] * 100 for k in keys])
            data.append(d); labels.append(a); cols.append(COL[a])
            out.setdefault(I.label, {})[a] = {'median_pct': round(float(np.median(d)), 1),
                                              'episodes_cheaper': int((d < 0).sum()), 'n': len(d)}
        bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False, medianprops={'color': '#191919'})
        for patch, c in zip(bp['boxes'], cols):
            patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
        for k, (d, c) in enumerate(zip(data, cols)):
            ax.scatter(k + 1 + RNG.uniform(-0.15, 0.15, len(d)), d, s=9, color=c, lw=0, alpha=0.8, zorder=3)
        ax.axhline(0, color=HEUR_C, lw=1.2, ls='--')
        ax.set_xticks([1, 2], labels)
        ax.set_title(f'{I.label}: vs {I.heur_name}')
        ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('per test episode: (policy - heuristic) / heuristic  [%]')
    fig.suptitle('Paired test episodes (50 shared-CRN episodes; policy = mean over the 5 seeds) vs the best heuristic', y=1.02)
    save(fig, 'F03_paired_episodes')
    FIG['F03_paired_episodes'] = out


def f4_decomposition(II):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    comp_c = ['#1757ac', '#6aabf1', '#c02f30']
    out = {}
    for ax, I in zip(axs, II):
        names, comps = [], []
        for a in I.arms:
            m = np.mean([np.mean(list(I.eps[a][s].values()), axis=0) for s in SEEDS], axis=0)
            names.append(a); comps.append(m[1:] / 1e9)
        names += ['heuristic', 'DP floor']
        comps += [np.mean(list(I.heur.values()), axis=0)[1:] / 1e9, np.mean(list(I.floor.values()), axis=0)[1:] / 1e9]
        comps = np.array(comps)
        bottom = np.zeros(len(names))
        for j, (lab, c) in enumerate(zip(['travel', 'maintenance', 'risk'], comp_c)):
            ax.bar(range(len(names)), comps[:, j], bottom=bottom, color=c, width=0.6, label=lab if I is II[0] else None,
                   edgecolor='white', linewidth=1)
            bottom += comps[:, j]
        ax.set_xticks(range(len(names)), names, rotation=40, ha='right')
        ax.set_title(f'{I.label}  (heuristic: {I.heur_name})')
        ax.grid(axis='x', visible=False)
        out[I.label] = {n.split('\n')[0]: [round(float(x), 3) for x in c] for n, c in zip(names, comps)}
    axs[0].set_ylabel('discounted cost per episode  [B EUR]')
    axs[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Where the cost goes: travel / maintenance / risk (selected policies, mean over seeds and test episodes)', y=1.02)
    save(fig, 'F04_cost_decomposition')
    FIG['F04_cost_decomposition'] = {'units': 'B EUR [travel, maintenance, risk]', **out}


def f5_tails(II):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    out = {}
    for ax, I in zip(axs, II):
        out[I.label] = {}
        entries = [(a, I.summary[a], COL[a]) for a in I.arms]
        entries += [(f'heuristic', I.refsum[I.heur_name], HEUR_C), ('DP floor', I.refsum['clairvoyant'], FLOOR_C)]
        for k, (a, r, c) in enumerate(entries):
            p50, p90, cv = (float(r[x]) / I.floor_mean for x in ('p50', 'p90', 'cvar10'))
            ax.plot([k, k], [p50, cv], color=c, lw=1.2, alpha=0.6)
            ax.scatter([k], [p50], marker='o', s=28, color=c, zorder=3, label='P50' if (k == 0 and I is II[0]) else None)
            ax.scatter([k], [p90], marker='^', s=34, color=c, zorder=3, label='P90' if (k == 0 and I is II[0]) else None)
            ax.scatter([k], [cv], marker='s', s=28, color=c, zorder=3, label='CVaR10' if (k == 0 and I is II[0]) else None)
            out[I.label][a] = {'p50': round(p50, 3), 'p90': round(p90, 3), 'cvar10': round(cv, 3)}
        ax.set_xticks(range(len(entries)), [e[0] for e in entries], rotation=40, ha='right')
        ax.set_title(I.label)
        ax.grid(axis='x', visible=False)
    axs[0].set_ylabel('cost / DP floor (mean)')
    axs[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Tails: median, 90th percentile and CVaR10 of the test-episode cost (pooled over seeds)', y=1.02)
    save(fig, 'F05_tails')
    FIG['F05_tails'] = out


def f6_actions(II):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    acts = [('renov_per_ep', 'renovations', '#1757ac'), ('repair_per_ep', 'repairs', '#6aabf1'),
            ('restrict_per_ep', 'restrictions', '#b6d5f8')]
    out = {}
    for ax, I in zip(axs, II):
        entries = [(a, I.summary[a]) for a in I.arms] + [('heuristic', I.refsum[I.heur_name]), ('DP floor', I.refsum['clairvoyant'])]
        x = np.arange(len(entries))
        for j, (k, lab, c) in enumerate(acts):
            v = [float(r[k]) if r.get(k, '') not in ('', None) else np.nan for _a, r in entries]
            ax.bar(x + (j - 1) * 0.26, v, width=0.24, color=c, label=lab if I is II[0] else None)
        ax.set_xticks(x, [e[0] for e in entries], rotation=40, ha='right')
        ax.set_title(I.label)
        ax.grid(axis='x', visible=False)
        out[I.label] = {a: {lab: (round(float(r[k]), 1) if r.get(k, '') not in ('', None) else None) for k, lab, _c in acts}
                        for a, r in entries}
    axs[0].set_ylabel('actions per test episode')
    axs[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('What the policies do: renovations, repairs and restrictions per episode', y=1.02)
    save(fig, 'F06_actions')
    FIG['F06_actions'] = out


def val_curve(rd: Path):
    pts = []
    for sd in (rd / 'snapshots').glob('t_*s'):
        p = sd / 'eval_summary.csv'
        if p.exists():
            v = [float(r['disc_cost']) for r in rows(p)]
            if v:
                pts.append((int(sd.name[2:-1]) / 3600, float(np.mean(v))))
    pv = rd / 'posthoc_eval_val' / 'eval_summary.csv'
    final = None
    if pv.exists():
        v = [float(r['disc_cost']) for r in rows(pv)]
        if v:
            final = float(np.mean(v))
    return sorted(pts), final


def f7_learning(II):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    out = {}
    YMAX = 3.5
    for ax, I in zip(axs, II):
        out[I.label] = {}
        ax.axhline(I.heur_val / I.floor_mean, color=HEUR_C, lw=1.5, ls='--', label='best heuristic (validation)' if I is II[0] else None)
        ax.axhline(1.0, color=FLOOR_C, lw=1.5, label='DP floor (test)' if I is II[0] else None)
        n_final = 0
        for a in I.arms:
            grid = np.arange(0.5, 48.5, 0.5)
            curves = []
            for s in SEEDS:
                rd = I.runs[a][s]
                pts, final = val_curve(rd)
                if not pts:
                    continue
                h, v = map(np.array, zip(*pts))
                ax.plot(h, v / I.floor_mean, color=COL[a], lw=0.6, alpha=0.25)
                curves.append(np.interp(grid, h, v, left=np.nan, right=np.nan))
                sel = json.loads((rd / 'selected.json').read_text())
                if sel.get('tag') == 'final_val':
                    n_final += 1
                    ax.scatter([48.3], [sel['validation_mean'] / I.floor_mean], marker='*', s=70, color=COL[a],
                               edgecolor='#191919', linewidth=0.5, zorder=5)
                else:
                    ax.scatter([sel['elapsed_seconds'] / 3600], [sel['validation_mean'] / I.floor_mean], marker='o', s=16,
                               color=COL[a], edgecolor='#191919', linewidth=0.4, zorder=5)
            with np.errstate(all='ignore'):
                m = np.nanmedian(np.array(curves), axis=0) / I.floor_mean
            ax.plot(grid, m, color=COL[a], lw=2, label=a if I is II[0] else None)
            out[I.label][a] = {'best_val_x_floor_seedmean_curve': round(float(np.nanmin(m)), 3),
                               'hour_of_min': float(grid[np.nanargmin(m)])}
        out[I.label]['runs_selecting_final_agent'] = n_final
        ax.set_ylim(0.9, YMAX)
        ax.set_xlim(0, 49)
        ax.set_xlabel('training hours')
        ax.set_title(f'{I.label}  ({n_final} runs selected the final agent, *)')
    axs[0].set_ylabel('validation cost (10 episodes) / DP floor')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=9, fontsize=8, bbox_to_anchor=(0.5, -0.09))
    fig.suptitle(f'Learning curves: validation cost of every snapshot (thin = seeds, thick = median over seeds; dot = '
                 f'selected snapshot, * = final agent selected; cut off above {YMAX}x)', y=1.02)
    save(fig, 'F07_learning_curves')
    FIG['F07_learning_curves'] = out


def f8_durations(I0):
    """CV 0 = exp2_bcn20 (floor/heuristic from bcnmixed20g); CV 0.1 / 0.3 = exp2_dur."""
    pts = {'DP floor': [], 'best heuristic': [], 'T': [], 'PADC_CO_T': []}
    heur_names = []
    for cv, inst, ns, ref in ((0.0, 'bcnmixed20g', 'exp2_bcn20', 'bcnmixed20g'), (0.1, 'bcnmixed20g_cv10', 'exp2_dur', 'exp2_dur'),
                              (0.3, 'bcnmixed20g_cv30', 'exp2_dur', 'exp2_dur')):
        g = gamma_of(inst)
        fl = trace_episodes(R / ref / f'{inst}_clairvoyant' / 'eval_episodes.csv', g)
        bh = json.loads((R / ref / 'best_heuristic.json').read_text())[inst]
        he = trace_episodes(ROOT / bh['run_dir'] / 'eval_episodes.csv', g)
        heur_names.append(bh['heuristic'])
        pts['DP floor'].append((cv, np.mean([v[0] for v in fl.values()]) / 1e9, None))
        pts['best heuristic'].append((cv, np.mean([v[0] for v in he.values()]) / 1e9, None))
        for a in ('T', 'PADC_CO_T'):
            sm = np.array([np.mean([v[0] for v in ppo_episodes(R / ns / f'{inst}_{a}_s{s}').values()]) for s in SEEDS]) / 1e9
            pts[a].append((cv, sm.mean(), ci95(sm)))
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style = {'DP floor': dict(color=FLOOR_C, ls='-'), 'best heuristic': dict(color=HEUR_C, ls='--'),
             'T': dict(color=COL['T'], ls='-'), 'PADC_CO_T': dict(color=COL['PADC_CO_T'], ls='-')}
    for k, p in pts.items():
        x = [q[0] for q in p]; y = [q[1] for q in p]
        ax.plot(x, y, marker='o', lw=2, label=k, **style[k])
        for q in p:
            if q[2] is not None:
                ax.errorbar(q[0], q[1], yerr=[[q[1] - q[2][0]], [q[2][1] - q[1]]], color=style[k]['color'], capsize=3, lw=1.2)
        ax.annotate(k, (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8,
                    color='#333333')
    ax.set_xticks([0, 0.1, 0.3], ['0 (deterministic)', '0.1', '0.3'])
    ax.set_xlim(-0.03, 0.4)
    ax.set_xlabel('coefficient of variation of the renovation duration (mean held)')
    ax.set_ylabel('expected discounted cost per episode  [B EUR]')
    ax.set_title('Bcn20 with stochastic renovation durations (CI = 95 % over 5 seeds)')
    note = '' if (R / 'exp2_dur' / 'bcnmixed20g_cv30_leadtime').is_dir() else '  (CV 0.3: best of 7/8 heuristics, leadtime pending)'
    ax.text(0.0, -0.2, f'best heuristic: {" / ".join(heur_names)}{note}', transform=ax.transAxes, fontsize=7, color='#666666')
    save(fig, 'F08_durations')
    FIG['F08_durations'] = {k: [[q[0], round(q[1], 3)] + ([round(q[2][0], 3), round(q[2][1], 3)] if q[2] else []) for q in p]
                            for k, p in pts.items()} | {'heuristics': heur_names, 'units': 'B EUR'}


def f9_cuts():
    from experiments.cut_epochs import eval_file, load_states
    from env.network import load_network
    from agents.heuristics import ZoneCutGuard
    inst = 'sf38g'
    ij = json.loads((ROOT / 'instances' / f'instance_{inst}.json').read_text())
    net = load_network(ij['network'], n_assets=ij['n_assets'], asset_links=ij.get('asset_links'))
    T = int(round(ij['years'] / ij['dt']))
    g = ZoneCutGuard(net)

    def cuts(rd):
        C, tr, ep = load_states(eval_file(rd), ij['n_assets'], T)
        cut = np.array([g.splits(np.flatnonzero(c)) for c in C])
        return cut.sum() / len(np.unique(ep)), tr[cut].sum() / tr.sum()
    groups = [('DP floor (unguarded)', [R / 'sfg' / f'{inst}_clairvoyant'], FLOOR_C)]
    groups += [(f'{a} (guarded, 5 seeds)', [R / 'exp1_sf' / f'{inst}_{a}_s{s}' for s in SEEDS], COL[a]) for a in ARMS]
    groups += [('tuned heuristics (8)', [d for d in (R / 'sfg').iterdir() if d.name.startswith(inst + '_') and
                                         (d / 'best_params.json').exists()], HEUR_C),
               ('SafeReactive', [R / 'sfg_untuned' / f'{inst}_safereactive'], SAFE_C)]
    old = [d for d in (R / 'sfg').iterdir() if d.name.startswith(inst + '_') and (d / 'selected.json').exists()]
    groups += [('earlier PPO runs, unguarded\n(sfg, 13 arms x 2 seeds)', old, '#c2c2c2')]
    vals = [(lab, np.mean([cuts(rd) for rd in rds], axis=0), c) for lab, rds, c in groups]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    y = np.arange(len(vals))[::-1]
    for ax, j, xl in ((axs[0], 0, 'zone-cut epochs per test episode'), (axs[1], 1, 'share of travel cost spent in cut epochs')):
        ax.barh(y, [v[1][j] * (100 if j else 1) for v in vals], color=[v[2] for v in vals], height=0.6)
        for yy, v in zip(y, vals):
            ax.text(v[1][j] * (100 if j else 1), yy, f' {v[1][j] * (100 if j else 1):.1f}{" %" if j else ""}', va='center',
                    fontsize=8, color='#333333')
        ax.set_xlabel(xl + (' [%]' if j else ''))
        ax.grid(axis='y', visible=False)
    axs[0].set_yticks(y, [v[0] for v in vals])
    fig.suptitle('SF38g: epochs in which the closed set cuts a zone off (5 cutting asset pairs, 198 triples)', y=1.0)
    save(fig, 'F09_zone_cuts_sf38g')
    FIG['F09_zone_cuts_sf38g'] = {v[0].replace('\n', ' '): {'cuts_per_episode': round(float(v[1][0]), 2),
                                                           'travel_share_pct': round(float(v[1][1]) * 100, 1)} for v in vals}


def f10_critic(II):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    out = {}
    for j, (key, lab) in enumerate((('critic_bias_pct', 'critic bias [% of realized future cost]'),
                                    ('critic_corr', 'correlation critic vs realized future cost'))):
        ax = axs[j]
        for i, I in enumerate(II):
            for k, a in enumerate(I.arms):
                v = I.summary[a].get(key, '')
                if v in ('', None):
                    continue
                x = k + (i - 1) * 0.25
                ax.scatter([x], [float(v)], color=COL[a], marker=['o', 's', '^'][i], s=30, zorder=3,
                           label=I.label if (k == 0 and j == 0) else None)
                out.setdefault(I.label, {}).setdefault(a, {})[key] = round(float(v), 2)
        ax.axhline(0, color='#c2c2c2', lw=1)
        ax.set_xticks(range(len(ARMS)), ARMS, rotation=40, ha='right')
        ax.set_ylabel(lab)
        ax.grid(axis='x', visible=False)
    leg = axs[0].legend(loc='lower left', fontsize=8)
    for h in leg.legend_handles:
        h.set_color('#666666')
    fig.suptitle('Critic calibration of the final agents (probe in the critic\'s own units; marker = instance)', y=1.02)
    save(fig, 'F10_critic_calibration')
    FIG['F10_critic_calibration'] = out


def f11_screens():
    def load(p):
        raw = gzip.open(p).read() if str(p).endswith('.gz') else Path(p).read_bytes()
        res = json.loads(raw)
        return {c['cand']: c['summary']['ratio_total'] for c in res['candidates'] if 'summary' in c}
    sets = [('Bcn20 (2026-11 screen; red dashed = chosen 49)', load(SCREEN20), [49]),
            ('Bcn40', load(R / '_screen' / 'bcnmixed40g.json'), None),
            ('Bcn80', load(R / '_screen' / 'bcnmixed80g.json'), None)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, gridspec_kw={'wspace': 0.25})
    out = {}
    bins = np.linspace(0.9, 1.45, 45)
    for ax, (lab, d, mark) in zip(axs, sets):
        v = np.array(list(d.values()))
        top = sorted(d, key=lambda c: -d[c])[:3]
        ax.hist(v, bins=bins, color='#84b9f3', edgecolor='white')
        for c in top:
            ax.axvline(d[c], color='#1757ac', lw=1.2)
        for c in mark or []:
            ax.axvline(d[c], color='#c02f30', lw=1.5, ls='--')
        tops = ', '.join(f'{c} ({d[c]:.3f})' for c in top)
        ax.set_title(f'{lab}\nmedian {np.median(v):.3f}\ntop 3 (blue lines): {tops}', fontsize=8.5)
        ax.set_xlabel('exact / additive cost under SafeReactive')
        ax.grid(axis='x', visible=False)
        out[lab] = {'n': len(v), 'median': round(float(np.median(v)), 3), 'p90': round(float(np.percentile(v, 90)), 3),
                    'top3': {int(c): round(float(d[c]), 3) for c in top}}
    axs[0].set_ylabel('candidates (of 500)')
    fig.suptitle('d_init screens: how strongly closures couple (500 random initial conditions x 10 SafeReactive rollouts)', y=1.05)
    save(fig, 'F11_screens')
    FIG['F11_screens'] = out


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    II = [Inst(*x) for x in INST]
    f1_benchmark(II)
    f2_factorial(II)
    f3_paired(II)
    f4_decomposition(II)
    f5_tails(II)
    f6_actions(II)
    f7_learning(II)
    f8_durations(II[2])
    f9_cuts()
    f10_critic(II)
    f11_screens()
    (OUT / 'figures.json').write_text(json.dumps(FIG, indent=1, default=float) + '\n')
    print('wrote figures.json')


if __name__ == '__main__':
    main()
