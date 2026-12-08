"""Per-instance best tuned heuristic, selected on validation episodes (decision #23, 2026-10-21).

Reads every Optuna-heuristic run under results/<namespace>/<inst>_<heuristic>/ (written by
configs/gen_exp5_heuristics.py): the validation pass <run>/validation/eval_episodes.csv
(eval_seed + 1000) and the test pass <run>/eval_episodes.csv (eval_seed). Per instance the
heuristic with the lowest mean discounted VALIDATION cost is selected; its TEST episodes are the
"best heuristic" baseline. The test means of the other heuristics are listed for the record but
never enter the selection.

  python experiments/select_best_heuristic.py --namespace exp5_heuristics [--n-val 10] [--n-test 50]

Output: results/<namespace>/heuristics_summary.csv (all runs) and best_heuristic.json
(per instance: heuristic, run dir, validation mean, test mean, n). An instance with a heuristic
whose validation pass is incomplete is reported but not selected.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent


def _gamma(run_dir: Path) -> float:
    cfg = json.loads((run_dir / 'config.json').read_text())
    inst = json.loads((_ROOT / cfg['instance']).read_text())
    return float(inst.get('gamma', 0.97)) ** float(inst.get('dt', 0.5))


def _disc_costs(path: Path, gamma: float) -> np.ndarray:
    """Discounted total cost per complete episode (truncated episodes dropped)."""
    if not path.exists():
        return np.array([])
    ep, t, c = [], [], []
    with io.open(path, newline='') as f:
        rd = csv.reader(f)
        hdr = next(rd, None)
        if hdr is None:
            return np.array([])
        ie, it, ic = hdr.index('episode'), hdr.index('t'), hdr.index('cost')
        for row in rd:
            ep.append(int(row[ie])); t.append(int(row[it])); c.append(float(row[ic]))
    if not ep:
        return np.array([])
    ep, t, c = np.array(ep), np.array(t), np.array(c)
    disc = np.zeros(ep.max() + 1)
    np.add.at(disc, ep, c * gamma ** t)
    full = np.bincount(ep, minlength=len(disc)) == t.max() + 1
    return disc[full]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--namespace', default='exp5_heuristics')
    ap.add_argument('--n-val', type=int, default=10, help='validation episodes a run must have')
    ap.add_argument('--n-test', type=int, default=50, help='test episodes expected (reported only)')
    a = ap.parse_args()

    root = _ROOT / 'results' / a.namespace
    runs = sorted(d for d in root.iterdir() if d.is_dir() and (d / 'config.json').exists())
    if not runs:
        sys.exit(f'no runs under {root}')

    rows = []
    for d in runs:
        cfg = json.loads((d / 'config.json').read_text())
        heur = (cfg['agent'].get('extra') or {}).get('heuristic_type')
        if heur is None:        # PPO / floor runs sharing the namespace (sfg, bcnmixed*)
            continue
        inst = Path(cfg['instance']).stem.removeprefix('instance_')
        g = _gamma(d)
        val, test = _disc_costs(d / 'validation' / 'eval_episodes.csv', g), _disc_costs(d / 'eval_episodes.csv', g)
        rows.append({'instance': inst, 'heuristic': heur, 'run_dir': d.relative_to(_ROOT).as_posix(),
                     'n_val': len(val), 'val_mean': float(val.mean()) if len(val) else np.nan,
                     'n_test': len(test), 'test_mean': float(test.mean()) if len(test) else np.nan})

    best = {}
    for inst in sorted({r['instance'] for r in rows}):
        rs = [r for r in rows if r['instance'] == inst]
        short = [r['heuristic'] for r in rs if r['n_val'] < a.n_val]
        if short:
            print(f'{inst}: validation incomplete for {short} -- not selected')
            continue
        b = min(rs, key=lambda r: r['val_mean'])
        b['selected'] = True
        best[inst] = {k: b[k] for k in ('heuristic', 'run_dir', 'n_val', 'val_mean', 'n_test', 'test_mean')}
        if b['n_test'] < a.n_test:
            print(f'{inst}: selected {b["heuristic"]} has only {b["n_test"]}/{a.n_test} test episodes')

    out_csv = root / 'heuristics_summary.csv'
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['instance', 'heuristic', 'n_val', 'val_mean',
                                          'n_test', 'test_mean', 'selected', 'run_dir'])
        w.writeheader()
        for r in rows:
            w.writerow({**r, 'selected': bool(r.get('selected', False))})
    (root / 'best_heuristic.json').write_text(json.dumps(best, indent=2) + '\n')

    for r in sorted(rows, key=lambda r: (r['instance'], r['val_mean'])):
        print(f"{r['instance']:10s} {r['heuristic']:17s} val {r['val_mean'] / 1e9:8.3f} B (n={r['n_val']:2d})  "
              f"test {r['test_mean'] / 1e9:8.3f} B (n={r['n_test']:2d}){'  <- selected' if r.get('selected') else ''}")
    print(f'wrote {out_csv.relative_to(_ROOT)} and best_heuristic.json')


if __name__ == '__main__':
    main()
