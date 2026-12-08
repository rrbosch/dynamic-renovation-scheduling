"""Seed-level comparison of trained arms against the best tuned heuristic and the floor.

For one namespace + instance, per RL arm (runs <instance>_<arm>_s<seed>):
  - per-seed mean test cost of the SELECTED policy (decision #14), read with
    process_results._episode_costs (policy 'selected'), CRN-indexed (eval_seed episodes);
  - mean over seeds, 95 % t-CI over seed means;
  - ratio to the floor (the <instance>_clairvoyant run) on the same episodes;
  - % vs the best heuristic (best_heuristic.json, its test episodes, same CRN episodes);
  - seed-level paired tests vs the best heuristic on the per-seed mean differences
    d_s = mean_e(arm_s,e - heur_e) over the common episodes:
      * one-sample t-test (H0: E[d] = 0),
      * exact sign-flip permutation test (all 2^n sign vectors, two-sided, statistic |mean d|;
        no randomness; note the minimum attainable p is 2/2^n, e.g. 0.0625 for n = 5),
  - secondary: episode-level Wilcoxon signed-rank on the seed-mean episode profile vs the heuristic
    (the process_results convention; it ignores seed variance, so it is not the primary test);
  - Holm-adjusted p-values over the arms of the instance, separately per test;
  - selected snapshot per seed (hours of training, position among the candidates: flags first/last).

  python -P experiments/analyze_seed_level.py --namespace bcnmixed20g --instance bcnmixed20g
  python -P experiments/analyze_seed_level.py --namespace sfg_padcfix --instance sf20g --ref-namespace sfg

--ref-namespace: where the floor (clairvoyant) run and best_heuristic.json live (default: --namespace).
Output: results/<namespace>/seed_level_<instance>.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from experiments import process_results as pr  # noqa: E402


def _costs(run_dir: Path) -> np.ndarray | None:
    pr._POLICY = 'selected'
    return pr._episode_costs(run_dir)


def _holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN entries pass through)."""
    idx = [i for i, v in enumerate(p) if not np.isnan(v)]
    m = len(idx)
    adj = [np.nan] * len(p)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: p[i])):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def _sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value for mean(d) = 0."""
    n = len(d)
    if n == 0:
        return np.nan
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    null = np.abs((signs * d).mean(axis=1))
    return float(np.mean(null >= obs - 1e-12 * max(1.0, obs)))


def _selection(run_dir: Path) -> tuple[str, str]:
    """(selected hours, position flag) from selected.json and the snapshot list."""
    sj = run_dir / 'selected.json'
    if not sj.exists():
        return '', 'no selected.json'
    sel = json.loads(sj.read_text())
    snaps = sorted(int(d.name[2:-1]) for d in (run_dir / 'snapshots').glob('t_*s'))
    tag = sel.get('tag', '')
    hrs = f"{float(sel.get('elapsed_seconds', np.nan)) / 3600:.1f}"
    if tag == 'final_val':
        return 'final', 'LAST(final)'
    if sel.get('provisional'):
        return hrs, 'provisional'
    t = int(round(float(sel.get('elapsed_seconds', -1))))
    if snaps and t == snaps[0]:
        return hrs, 'FIRST'
    if snaps and t == snaps[-1]:
        return hrs, 'last-snapshot'
    return hrs, ''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--namespace', required=True)
    ap.add_argument('--instance', required=True)
    ap.add_argument('--ref-namespace', default=None, help='namespace of floor + best_heuristic.json')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    ns_dir = _ROOT / 'results' / a.namespace
    ref_dir = _ROOT / 'results' / (a.ref_namespace or a.namespace)

    floor_dir = ref_dir / f'{a.instance}_clairvoyant'
    floor = _costs(floor_dir) if floor_dir.exists() else None
    bh = json.loads((ref_dir / 'best_heuristic.json').read_text()).get(a.instance)
    if bh is None:
        sys.exit(f'no best heuristic for {a.instance} in {ref_dir}/best_heuristic.json')
    heur = _costs(_ROOT / bh['run_dir'])
    if heur is None:
        sys.exit(f"no test episodes for {bh['run_dir']}")
    print(f"best heuristic: {bh['heuristic']} (test mean {np.nanmean(heur) / 1e9:.4f} B, "
          f"n={int((~np.isnan(heur)).sum())}); floor: "
          f"{'none' if floor is None else f'{np.nanmean(floor) / 1e9:.4f} B'}")

    # RL arms: <instance>_<arm>_s<seed> dirs with a selection record
    cells: dict[str, dict[int, Path]] = {}
    for d in sorted(p for p in ns_dir.iterdir() if p.is_dir()):
        if not ((d / 'selected.json').exists() or (d / 'posthoc_eval_selected').is_dir()):
            continue
        inst, arm, seed = pr._parse_run(d)
        if inst == a.instance:
            cells.setdefault(arm, {})[seed] = d

    rows = []
    for arm, seeds in sorted(cells.items()):
        seed_ids, means, diffs, hours, flags, n_eps = [], [], [], [], [], []
        profiles = []
        for s, d in sorted(seeds.items()):
            c = _costs(d)
            if c is None:
                print(f'WARNING: {d.name}: no selected-policy costs')
                continue
            src = pr._EVAL_SOURCE.get(d.name, '?')
            if src != 'selected':
                print(f'WARNING: {d.name}: costs from {src!r}, not posthoc_eval_selected')
            n = min(len(c), len(heur))
            m = ~np.isnan(c[:n]) & ~np.isnan(heur[:n])
            seed_ids.append(s)
            means.append(float(np.nanmean(c)))
            diffs.append(float((c[:n][m] - heur[:n][m]).mean()))
            n_eps.append(int(m.sum()))
            h, f = _selection(d)
            hours.append(h); flags.append(f)
            profiles.append(c)
        if not means:
            continue
        means_a, diffs_a = np.array(means), np.array(diffs)
        k = len(means_a)
        mean = float(means_a.mean())
        half = (stats.t.ppf(0.975, k - 1) * means_a.std(ddof=1) / np.sqrt(k)) if k > 1 else np.nan
        hmean = float(np.nanmean(heur))
        prof = pr._nanmean_rows(profiles)
        n = min(len(prof), len(heur))
        m = ~np.isnan(prof[:n]) & ~np.isnan(heur[:n])
        delta = prof[:n][m] - heur[:n][m]
        p_w = float(stats.wilcoxon(delta).pvalue) if m.sum() > 1 and np.any(delta != 0) else np.nan
        p_t = float(stats.ttest_1samp(diffs_a, 0.0).pvalue) if k > 1 else np.nan
        row = {
            'instance': a.instance, 'arm': arm, 'n_seeds': k,
            'seeds': '/'.join(map(str, seed_ids)),
            'n_paired_episodes': '/'.join(map(str, n_eps)),
            'seed_means_M': '/'.join(f'{v / 1e6:.1f}' for v in means_a),
            'mean_M': mean / 1e6,
            'ci95_lo_M': (mean - half) / 1e6, 'ci95_hi_M': (mean + half) / 1e6,
            'ratio_floor': (mean / float(np.nanmean(floor))) if floor is not None else np.nan,
            'heuristic': bh['heuristic'], 'heur_mean_M': hmean / 1e6,
            'pct_vs_heur': float(diffs_a.mean() / hmean * 100.0),
            'seed_pct_vs_heur': '/'.join(f'{v / hmean * 100:+.1f}' for v in diffs_a),
            'n_seeds_better': int((diffs_a < 0).sum()),
            'p_t_seed': p_t, 'p_signflip_seed': _sign_flip_p(diffs_a),
            'p_wilcoxon_episode': p_w,
            'sel_hours': '/'.join(hours), 'sel_flags': '/'.join(f or '-' for f in flags),
        }
        rows.append(row)

    for key in ('p_t_seed', 'p_signflip_seed', 'p_wilcoxon_episode'):
        for r, adj in zip(rows, _holm([r[key] for r in rows])):
            r[f'{key}_holm'] = adj

    out = Path(a.out) if a.out else ns_dir / f'seed_level_{a.instance}.csv'
    with io.open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fmt = '{:15s} {:>2s} {:>8s} {:>19s} {:>6s} {:>7s} {:>4s} {:>7s} {:>7s} {:>7s} {:>7s}  {}'
    print(fmt.format('arm', 'n', 'mean(M)', 'CI95(M)', '/floor', 'vsH%', 'bet', 't_holm',
                     'sf_holm', 'wx_holm', 'sf_raw', 'sel hours [flags]'))
    for r in rows:
        print(fmt.format(r['arm'][:15], str(r['n_seeds']), f"{r['mean_M']:.1f}",
                         f"[{r['ci95_lo_M']:.1f},{r['ci95_hi_M']:.1f}]", f"{r['ratio_floor']:.3f}",
                         f"{r['pct_vs_heur']:+.1f}", f"{r['n_seeds_better']}/{r['n_seeds']}",
                         f"{r['p_t_seed_holm']:.3g}", f"{r['p_signflip_seed_holm']:.3g}",
                         f"{r['p_wilcoxon_episode_holm']:.3g}", f"{r['p_signflip_seed']:.3g}",
                         f"{r['sel_hours']} [{r['sel_flags']}]"))
        print(f"{'':15s}    seed means (M): {r['seed_means_M']}   seed vs H %: {r['seed_pct_vs_heur']}")
    print(f'wrote {out.relative_to(_ROOT)}')


if __name__ == '__main__':
    main()
