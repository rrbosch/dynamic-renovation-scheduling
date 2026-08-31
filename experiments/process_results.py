"""Standardized results processing with seed variance (EXPERIMENTS.md W8).

Walks one results namespace (e.g. results/exp3/), groups runs by
(instance, arm) over seeds, and emits a tidy summary CSV plus a printed table:

  mean            grand mean of per-seed mean discounted episode cost
  seed_std        std of the per-seed means (the seed-variance the paper reports)
  ci95_lo/hi      t-based 95% CI on the grand mean over seeds (df = n_seeds-1)
  p50/p90/cvar10  pooled over all episodes of all seeds
  d_vs_base_pct   paired mean delta vs --baseline on the shared-CRN episode
                  profile (episode-indexed means over seeds), in % of baseline
  wilcoxon_p      paired Wilcoxon on that episode profile (n = common episodes)

Run layout expected (the W8 in-job posthoc eval writes exactly this):
  results/<ns>/<instance>_<arm>_s<seed>/eval_curve.csv
  results/<ns>/<instance>_<arm>_s<seed>/(posthoc_eval|snapshots/t_*s)/eval_summary.csv
Runs without a seed suffix count as seed 42 (read from config.json when present).

Usage:
  python experiments/process_results.py --namespace exp3 [--baseline T] [--out summary.csv]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent

# t-distribution 97.5% quantiles for df = 1..9 (enough for <=10 seeds; falls
# back to 1.96 beyond) — avoids a hard scipy dependency for the CI itself.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
         6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def _episode_costs(run_dir: Path) -> np.ndarray | None:
    """Per-episode discounted costs of the run's FINAL policy, CRN-ordered."""
    candidates = [run_dir / 'posthoc_eval' / 'eval_summary.csv']
    snap_root = run_dir / 'snapshots'
    if snap_root.exists():
        snaps = sorted(snap_root.glob('t_*s'),
                       key=lambda d: int(d.name[2:-1]))
        candidates += [d / 'eval_summary.csv' for d in reversed(snaps)]
    for p in candidates:
        if p.exists():
            rows = list(csv.DictReader(io.open(p, newline='')))
            if rows:
                return np.array([float(r['disc_cost']) for r in rows])
    # wrap arms (rollout-on-eval) write only the online per-epoch trace:
    # discount it here (gamma from config.json -> instance file)
    ee = run_dir / 'eval_episodes.csv'
    if ee.exists():
        gamma = 0.97 ** 0.5
        try:
            cfg = json.loads((run_dir / 'config.json').read_text())
            inst = json.loads((_ROOT / cfg['instance']).read_text())
            gamma = float(inst.get('gamma', 0.97)) ** float(inst.get('dt', 0.5))
        except Exception:
            pass
        ep, t, c = [], [], []
        with io.open(ee, newline='') as f:
            rd = csv.reader(f)
            hdr = next(rd)
            ie, it, ic = hdr.index('episode'), hdr.index('t'), hdr.index('cost')
            for row in rd:
                ep.append(int(row[ie])); t.append(int(row[it])); c.append(float(row[ic]))
        if ep:
            ep = np.array(ep); t = np.array(t); c = np.array(c)
            T = t.max() + 1
            disc = np.zeros(ep.max() + 1)
            np.add.at(disc, ep, c * gamma ** t)
            full = np.bincount(ep) == T          # drop walltime-truncated episodes
            return disc[full] if full.any() else None
    return None


def _parse_run(run_dir: Path):
    """(instance, arm, seed) from the run dir; config.json wins where present."""
    name = run_dir.name
    seed = None
    m = re.search(r'_s(\d+)$', name)
    if m:
        seed = int(m.group(1))
        name = name[: m.start()]
    cfg_p = run_dir / 'config.json'
    instance = None
    if cfg_p.exists():
        try:
            cfg = json.loads(cfg_p.read_text())
            if seed is None:
                seed = int(cfg.get('seed', 42))
            inst_path = cfg.get('instance', '')
            instance = Path(inst_path).stem.replace('instance_', '')
        except Exception:
            pass
    if seed is None:
        seed = 42
    if instance and name.startswith(instance.replace('exp3_', '') + '_'):
        arm = name[len(instance.replace('exp3_', '')) + 1:]
        instance = instance.replace('exp3_', '')
    elif instance:
        arm = name[len(instance) + 1:] if name.startswith(instance + '_') else name
    else:
        # fall back: longest instance-ish prefix before the arm
        parts = name.split('_')
        instance, arm = parts[0], '_'.join(parts[1:])
    return instance, arm, seed


def process(namespace: str, baseline: str | None = None,
            out: str | None = None, cvar_alpha: float = 0.1):
    ns_dir = _ROOT / 'results' / namespace
    if not ns_dir.exists():
        raise SystemExit(f'{ns_dir} does not exist')

    # (instance, arm) -> {seed: per-episode costs}
    cells: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    skipped = []
    for run_dir in sorted(d for d in ns_dir.iterdir() if d.is_dir()):
        costs = _episode_costs(run_dir)
        if costs is None:
            skipped.append(run_dir.name)
            continue
        instance, arm, seed = _parse_run(run_dir)
        cells.setdefault((instance, arm), {})[seed] = costs
    if skipped:
        print(f'skipped (no eval_summary): {", ".join(skipped)}')

    rows = []
    # per-instance baseline episode profile (episode-indexed mean over seeds)
    base_profiles: dict[str, np.ndarray] = {}
    if baseline:
        for (inst, arm), seeds in cells.items():
            if arm == baseline:
                n_min = min(len(c) for c in seeds.values())
                base_profiles[inst] = np.mean(
                    [c[:n_min] for c in seeds.values()], axis=0)

    for (inst, arm), seeds in sorted(cells.items()):
        per_seed_mean = np.array([c.mean() for c in seeds.values()])
        n_seeds = len(per_seed_mean)
        mean = float(per_seed_mean.mean())
        seed_std = float(per_seed_mean.std(ddof=1)) if n_seeds > 1 else 0.0
        if n_seeds > 1:
            t = _T975.get(n_seeds - 1, 1.96)
            half = t * seed_std / np.sqrt(n_seeds)
        else:
            half = 0.0
        pooled = np.concatenate(list(seeds.values()))
        k = max(1, int(len(pooled) * cvar_alpha))
        cvar = float(np.sort(pooled)[-k:].mean())
        d_pct = wp = ''
        bp = base_profiles.get(inst)
        if bp is not None and arm != baseline:
            n_min = min(min(len(c) for c in seeds.values()), len(bp))
            prof = np.mean([c[:n_min] for c in seeds.values()], axis=0)
            delta = prof - bp[:n_min]
            d_pct = float(delta.mean() / bp[:n_min].mean() * 100.0)
            try:
                from scipy.stats import wilcoxon
                wp = float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
            except Exception:
                wp = ''
        rows.append({
            'instance': inst, 'arm': arm, 'n_seeds': n_seeds,
            'n_episodes_per_seed': min(len(c) for c in seeds.values()),
            'seeds': '/'.join(str(s) for s in sorted(seeds)),
            'mean': mean, 'seed_std': seed_std,
            'ci95_lo': mean - half, 'ci95_hi': mean + half,
            'p50': float(np.median(pooled)),
            'p90': float(np.percentile(pooled, 90)),
            f'cvar{int(cvar_alpha*100)}': cvar,
            'd_vs_base_pct': d_pct, 'wilcoxon_p': wp,
        })

    out_p = Path(out) if out else ns_dir / 'summary.csv'
    with io.open(out_p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out_p} ({len(rows)} cells)')

    fmt = '{:16s} {:22s} {:>2s} {:>10s} {:>9s} {:>10s} {:>8s} {:>9s}'
    print(fmt.format('instance', 'arm', 'ns', 'mean(M)', 'std(M)',
                     'cvar10(M)', 'd_base%', 'wilcoxon'))
    for r in rows:
        print(fmt.format(
            r['instance'][:16], r['arm'][:22], str(r['n_seeds']),
            f"{r['mean']/1e6:,.0f}", f"{r['seed_std']/1e6:,.0f}",
            f"{r[f'cvar{int(cvar_alpha*100)}']/1e6:,.0f}",
            (f"{r['d_vs_base_pct']:+.1f}" if r['d_vs_base_pct'] != '' else ''),
            (f"{r['wilcoxon_p']:.3f}" if isinstance(r['wilcoxon_p'], float) else '')))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--namespace', required=True, help='results/<namespace> to walk')
    ap.add_argument('--baseline', default=None,
                    help='arm name for paired-delta columns (e.g. T)')
    ap.add_argument('--out', default=None, help='output CSV (default results/<ns>/summary.csv)')
    ap.add_argument('--cvar-alpha', type=float, default=0.1)
    a = ap.parse_args()
    process(a.namespace, baseline=a.baseline, out=a.out, cvar_alpha=a.cvar_alpha)


if __name__ == '__main__':
    main()
