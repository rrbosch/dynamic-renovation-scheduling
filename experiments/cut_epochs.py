"""Zone-cut epochs per run on the test episodes (t < T): how often a policy closes a set that splits the zone set.

Port of RL Paper notes/sf_cost_tail_2026-11-16/cut_epochs.py with the namespaces as arguments (2026-12-15: the
unguarded DP floor vs the guarded policies on SF38g, decision #35). A cut epoch = the closed set after the action
(h > 0 or a renovation started) splits the zones (agents.heuristics.ZoneCutGuard.splits). Per run: cut epochs per
episode, share of the run's travel cost spent in cut epochs, the costliest cut epoch.

  python -P experiments/cut_epochs.py sfg:sf38g exp1_sf:sf38g
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def eval_file(rd: Path) -> Path:
    sj = rd / 'selected.json'
    if sj.exists():
        p = rd / 'posthoc_eval_selected' / 'eval_episodes.csv'
        if json.loads(sj.read_text()).get('tag') == 'final_val' or not p.exists():
            p = rd / 'posthoc_eval' / 'eval_episodes.csv'
        return p
    return rd / 'eval_episodes.csv'


def load_states(path: Path, n: int, T: int):
    with io.open(path, newline='') as f:
        rd = csv.reader(f)
        hdr = next(rd)
        rows = np.array([[float(x) for x in r] for r in rd])
    col = {h: i for i, h in enumerate(hdr)}
    blk = lambda p: rows[:, [col[f'{p}_{i}'] for i in range(n)]]                      # noqa: E731
    m = rows[:, col['t']] < T
    h, a = blk('h')[m], blk('a')[m].astype(int)
    closed = (h > 0) | (a == 2)
    return closed, rows[m, col['c_travel']], rows[m, col['episode']]


def main() -> None:
    from env.network import load_network
    from agents.heuristics import ZoneCutGuard
    for spec in sys.argv[1:]:
        ns, inst = spec.split(':')
        ij = json.loads((ROOT / 'instances' / f'instance_{inst}.json').read_text())
        net = load_network(ij['network'], n_assets=ij['n_assets'], asset_links=ij.get('asset_links'))
        T = int(round(ij['years'] / ij['dt']))
        g = ZoneCutGuard(net)
        base = ROOT / 'results' / ns
        runs = sorted(d for d in base.iterdir() if d.is_dir() and d.name.startswith(inst + '_'))
        unt = ROOT / 'results' / f'{ns}_untuned' / f'{inst}_safereactive'
        if unt.is_dir():
            runs.append(unt)
        print(f'\n== {ns}:{inst} ({ij["n_assets"]} assets) ==')
        print(f'   {"run":36s} {"cuts/ep":>8s} {"eps w/ cut":>10s} {"travel in cuts":>14s} {"max cut epoch (M)":>18s}')
        for rd in runs:
            p = eval_file(rd)
            if not p.exists():
                continue
            C, tr, ep = load_states(p, ij['n_assets'], T)
            cut = np.array([g.splits(np.flatnonzero(c)) for c in C])
            n_ep = len(np.unique(ep))
            share = tr[cut].sum() / tr.sum() if tr.sum() > 0 else 0.0
            mx = tr[cut].max() / 1e6 if cut.any() else 0.0
            print(f'   {rd.name:36s} {cut.sum() / n_ep:8.2f} {len(np.unique(ep[cut])):5d}/{n_ep:<4d} '
                  f'{share:14.1%} {mx:18.0f}')


if __name__ == '__main__':
    main()
