"""Speed test: 100 consecutive TAP solves with 1-4 random closures (2026-10-21).

Solvers (all warm-started the way they would be inside an episode):
  FW        env/tap.FastTAP as used today (Frank-Wolfe, linear-scan Dijkstra, warm start from the
            previous solve's link flows; memo cache disabled so every state is solved)
  FW-heap   the same Frank-Wolfe with a binary-heap Dijkstra (isolates the shortest-path cost)
  AlgB      env/tap_algb.AlgBTAP, bushes and origin flows kept across solves
  AlgB-cold AlgBTAP reset before every solve (isolates the value of the warm start)
Closure sequences over the instance's assets (both directions of each asset link at eta_ren x capacity):
  walk         each state differs from the previous by one closure added / removed / swapped
  independent  each state a fresh random set of 1-4 closures (worst case for any warm start)
Accuracy: relative total-travel-time error of every solve against a gap-1e-6 Algorithm B reference.

Run: python experiments/benchmark_tap_algb.py [--instance instances/instance_bcn80.json] [--n 100]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from env.network import load_network                       # noqa: E402
from env.tap import make_tap, _fw_line_search               # noqa: E402
from env.tap_algb import AlgBTAP, _dijkstra_heap            # noqa: E402
from numba import njit                                      # noqa: E402


@njit(cache=True)
def _aon_heap(od, origins, out_ptr, out_e, heads, tails, t, n_nodes, first_thru, dist, pred, hk, hv):
    flows = np.zeros(len(t))
    nz = od.shape[0]
    for oi in range(len(origins)):
        o = origins[oi]
        _dijkstra_heap(o, out_ptr, out_e, heads, t, n_nodes, first_thru, dist, pred, hk, hv)
        for s in range(nz):
            q = od[o, s]
            if q <= 0.0 or s == o:
                continue
            node = s
            while pred[node] != -1:
                e = pred[node]
                flows[e] += q
                node = tails[e]
                if node == o:
                    break
    return flows


class FWHeap:
    """Frank-Wolfe with a heap Dijkstra; warm start from the previous solve (as FastTAP)."""
    def __init__(self, net, tol):
        self.net, self.tol = net, tol
        ab = AlgBTAP(net)                                   # reuse its CSR / origin arrays
        self.a = (ab._od, ab._origins, ab._out_ptr, ab._out_e, ab._heads, ab._tails)
        self.nu, self.ft = ab._nu, ab._ft
        n, E = net.n_nodes, net.n_edges
        self.buf = (np.empty(n), np.empty(n, dtype=np.int64), np.empty(4 * E + 8), np.empty(4 * E + 8, dtype=np.int64))
        self.x = None
        self.last_iterations = 0

    def tt(self, x, caps):
        return self.net.free_flow_tt * (1.0 + self.net.bpr_beta * (x / caps) ** self.nu)

    def aon(self, t):
        return _aon_heap(*self.a, t, self.net.n_nodes, self.ft, *self.buf)

    def solve(self, caps):
        x = self.aon(self.net.free_flow_tt.copy()) if self.x is None else self.x.copy()
        it = 0
        for it in range(1, 1001):
            t = self.tt(x, caps); y = self.aon(t)
            if (t @ x - t @ y) / max(t @ y, 1e-12) < self.tol:
                break
            d = y - x
            lam = _fw_line_search(x, d, caps, self.net.free_flow_tt, self.net.bpr_beta, self.nu)
            x = np.maximum(x + lam * d, 0.0)
        self.x, self.last_iterations = x, it
        return x.copy()


def closure_sequences(n_assets, n, rng):
    walk, cur = [], set(rng.choice(n_assets, rng.integers(1, 5), replace=False).tolist())
    for _ in range(n):
        walk.append(sorted(cur))
        op = rng.choice(['add', 'remove', 'swap'])
        if (op == 'add' and len(cur) < 4) or len(cur) == 1:
            cur.add(int(rng.choice([a for a in range(n_assets) if a not in cur])))
        elif op == 'remove' or len(cur) == 4:
            cur.discard(int(rng.choice(sorted(cur))))
        else:
            cur.discard(int(rng.choice(sorted(cur))))
            cur.add(int(rng.choice([a for a in range(n_assets) if a not in cur])))
    indep = [sorted(rng.choice(n_assets, rng.integers(1, 5), replace=False).tolist()) for _ in range(n)]
    return {'walk': walk, 'independent': indep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--instance', default='instances/instance_bcn80.json')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    inst = json.loads((ROOT / a.instance).read_text())
    net = load_network(inst['network'], n_assets=inst['n_assets'], asset_links=inst['asset_links'])
    eta = float(inst.get('eta_ren', 0.05))
    asset_edges = [np.unique(row) for row in net.asset_edges]
    seqs = closure_sequences(len(asset_edges), a.n, np.random.default_rng(a.seed))

    def caps_of(closed):
        c = net.nominal_capacities.copy()
        for i in closed:
            c[asset_edges[i]] *= eta
        return c

    def ttt(x, caps):
        x = np.maximum(x, 0.0)
        return float((net.free_flow_tt * (1.0 + net.bpr_beta * (x / caps) ** np.asarray(net.bpr_nu))) @ x)

    print(f"{inst['network']} ({a.instance}): {net.n_nodes} nodes, {net.n_edges} edges, {len(asset_edges)} assets; "
          f"{a.n} solves per sequence")
    # reference: Algorithm B to gap 1e-6, warm along each sequence
    ref = {}
    for sname, seq in seqs.items():
        r = AlgBTAP(net, rel_gap_tol=1e-6); r.solve(net.nominal_capacities)
        ref[sname] = [ttt(r.solve(caps_of(cl)), caps_of(cl)) for cl in seq]
    results = []
    for tol in (1e-2, 1e-3):
        for sname, seq in seqs.items():
            for solver in ('FW', 'FW-heap', 'AlgB', 'AlgB-cold'):
                if solver == 'FW':
                    s = make_tap(net, backend='fast', rel_gap_tol=tol, cache_size=1)
                elif solver == 'FW-heap':
                    s = FWHeap(net, tol)
                else:
                    s = AlgBTAP(net, rel_gap_tol=tol)
                s.solve(net.nominal_capacities)            # untimed: compile + baseline equilibrium
                times, its, errs = [], [], []
                for k, cl in enumerate(seq):
                    caps = caps_of(cl)
                    if solver == 'AlgB-cold':
                        s.reset()
                    t0 = time.perf_counter(); x = s.solve(caps); times.append(time.perf_counter() - t0)
                    its.append(getattr(s, 'last_iterations', np.nan))
                    errs.append(abs(ttt(x, caps) / ref[sname][k] - 1.0))
                row = dict(tol=tol, sequence=sname, solver=solver, total_s=float(np.sum(times)),
                           mean_ms=1e3 * float(np.mean(times)), median_ms=1e3 * float(np.median(times)),
                           p90_ms=1e3 * float(np.percentile(times, 90)),
                           mean_iterations=float(np.nanmean(its)) if not np.all(np.isnan(its)) else None,
                           ttt_err_mean=float(np.mean(errs)), ttt_err_max=float(np.max(errs)))
                results.append(row)
                print(f"gap {tol:g} {sname:11s} {solver:9s} total {row['total_s']:7.2f} s  mean {row['mean_ms']:7.1f} ms  "
                      f"median {row['median_ms']:7.1f}  p90 {row['p90_ms']:7.1f}  it {row['mean_iterations'] if row['mean_iterations'] is not None else '-'}  "
                      f"TTT err mean {row['ttt_err_mean']:.1e} max {row['ttt_err_max']:.1e}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
