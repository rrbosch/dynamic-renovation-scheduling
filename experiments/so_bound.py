"""Certified lower bound on the per-epoch travel cost (synthesis paper, syn3, 2026-10-20).

The env's per-epoch travel cost is
    c_travel = K * (TSTT(f; c') - B),   K = traffic_cost_factor * vot * dt * 365 / 60,
where f are the Frank-Wolfe flows under the epoch's capacities c' (renovation / restriction cuts,
c' <= c_nominal elementwise) and B the total system travel time of the baseline equilibrium on the
intact network. Every FW iterate is a convex combination of all-or-nothing assignments, so f is a
feasible flow; with BPR times t_e(x; c) = t0_e (1 + beta (x/c)^nu) a capacity cut can only raise every
link time, hence
    TSTT(f; c') >= TSTT(f; c_nominal) >= SO(c_nominal)   (system optimum on the intact network),
and therefore c_travel >= K * (SO_lb - B) for EVERY epoch of every plan, where SO_lb is any valid lower
bound on SO(c_nominal). The constant is <= 0: closures can (Braess) lower total travel time, which is
why the realized per-epoch travel cost is occasionally negative and why the travel-free per-asset DP
(clairvoyant LB0) alone is not a provable lower bound.

SO_lb comes from Frank-Wolfe on the system-optimal objective Z(x) = sum_e x_e t_e(x_e) (convex): at each
iterate the linearisation Z(x) + grad Z(x).(y - x), with y the all-or-nothing flow on marginal costs
grad Z = t0 (1 + beta (1 + nu) (x/c)^nu), is a lower bound on min Z; the best one over the iterations is
reported.

CLI:  python experiments/so_bound.py configs/syn2_ana20_gamma_cv30_GA1.json [...] [--out results/syn3_so]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from env.tap import _aon_numba  # noqa: E402


def _marginal(x, cap, tt0, beta, nu):
    r = np.where(cap > 0, x / cap, 0.0)
    return tt0 * (1.0 + beta * (1.0 + nu) * r ** nu)


def _tstt(x, cap, tt0, beta, nu):
    r = np.where(cap > 0, x / cap, 0.0)
    return float(np.dot(x, tt0 * (1.0 + beta * r ** nu)))


def so_lower_bound(network, capacities=None, rel_gap: float = 1e-5, max_iter: int = 3000) -> dict:
    """Frank-Wolfe on the system-optimal objective; returns the best upper (feasible TSTT) and lower
    (linearisation) bounds on SO(capacities) and the final relative gap."""
    tt0 = np.asarray(network.free_flow_tt, float)
    cap = np.asarray(network.nominal_capacities if capacities is None else capacities, float)
    # Barcelona (D27) carries a per-link exponent: bpr_nu (and possibly bpr_beta) may be (E,) arrays
    beta = np.asarray(network.bpr_beta, float)
    nu = np.asarray(network.bpr_nu, float)
    od = network.od_matrix
    el = network.edge_list
    n_nodes, n_edges = int(network.n_nodes), int(network.n_edges)
    tails = el[:, 0].astype(np.int32)
    heads = el[:, 1].astype(np.int32)
    degree = np.bincount(tails, minlength=n_nodes)
    row_ptr = np.zeros(n_nodes + 1, dtype=np.int32)
    np.cumsum(degree, out=row_ptr[1:])
    pos = row_ptr[:-1].copy()
    col_idx = np.empty(n_edges, dtype=np.int32)
    edge_id = np.empty(n_edges, dtype=np.int32)
    for eid in range(n_edges):
        u = int(tails[eid]); slot = int(pos[u])
        col_idx[slot] = heads[eid]; edge_id[slot] = eid; pos[u] += 1
    ft = int(getattr(network, 'first_thru_node', 0))
    n_zones = od.shape[0]

    def aon(costs):
        return _aon_numba(od, row_ptr, col_idx, edge_id, costs, n_nodes, n_zones, n_edges, tails, ft)

    x = aon(tt0)
    lb, ub = -np.inf, _tstt(x, cap, tt0, beta, nu)
    it = 0
    gap = np.inf
    for it in range(1, max_iter + 1):
        g = _marginal(x, cap, tt0, beta, nu)
        y = aon(g)
        z = _tstt(x, cap, tt0, beta, nu)
        lb = max(lb, z + float(np.dot(g, y - x)))
        ub = min(ub, z)
        gap = (ub - lb) / max(abs(ub), 1e-12)
        if gap < rel_gap:
            break
        d = y - x
        lo, hi = 0.0, 1.0                       # exact line search: d/da Z(x + a d) = d . grad Z(x + a d)
        if float(np.dot(d, _marginal(x + d, cap, tt0, beta, nu))) <= 0.0:
            a = 1.0
        else:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if float(np.dot(d, _marginal(x + mid * d, cap, tt0, beta, nu))) < 0.0:
                    lo = mid
                else:
                    hi = mid
            a = 0.5 * (lo + hi)
        x = np.maximum(x + a * d, 0.0)
    ub = min(ub, _tstt(x, cap, tt0, beta, nu))
    return {'so_ub': float(ub), 'so_lb': float(lb), 'rel_gap': float(gap), 'iterations': int(it)}


_SO_CACHE: dict = {}


def _network_key(net) -> tuple:
    import hashlib
    h = hashlib.sha256()
    for arr in (net.free_flow_tt, net.nominal_capacities, net.bpr_beta, net.bpr_nu, net.od_matrix, net.edge_list):
        h.update(np.ascontiguousarray(np.asarray(arr, float)).tobytes())
    return (h.hexdigest(),)


def travel_floor(env, rel_gap: float = 1e-3, max_iter: int = 3000) -> dict:
    """Per-epoch lower bound on c_travel for this env (constant, <= 0) and its ingredients. The SO bound
    is computed once per network (instances of one ladder share network and demand). The FW duality
    bound is valid at every iteration, so a looser rel_gap only makes the floor slightly weaker."""
    cfg = env.config
    key = _network_key(env.network) + (rel_gap, max_iter)
    if key not in _SO_CACHE:
        _SO_CACHE[key] = so_lower_bound(env.network, rel_gap=rel_gap, max_iter=max_iter)
    so = _SO_CACHE[key]
    B = float(env._c_travel_baseline)
    K = float(cfg.traffic_cost_factor) * float(cfg.vot) * float(cfg.dt) * 365.0 / 60.0
    return {**so, 'baseline_tstt': B, 'K': K,
            'travel_floor_per_epoch': K * (so['so_lb'] - B),
            'gamma_per_epoch': float(cfg.gamma) ** float(cfg.dt)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('configs', nargs='+')
    ap.add_argument('--out', default='results/syn3_so')
    ap.add_argument('--rel-gap', type=float, default=1e-3)
    a = ap.parse_args(argv)
    from experiments.configs import ExperimentConfig, build_experiment
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    for c in a.configs:
        raw = json.loads(Path(c).read_text(encoding='utf8'))
        raw['run_name'] = '_so/x'
        raw.setdefault('training', {})['n_workers'] = 1
        raw['agent'] = {'agent_type': 'reactive', 'extra': {}} if False else raw['agent']
        raw['agent'].setdefault('extra', {})['init_plan_path'] = ''
        env, _, _ = build_experiment(ExperimentConfig.from_json(json.dumps(raw)))
        res = travel_floor(env, rel_gap=a.rel_gap)
        inst = Path(raw['instance']).stem.replace('instance_syn_', '')
        res.update({'instance': raw['instance'], 'config': c})
        (out / f'{inst}.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf8')
        print(f"{inst}: SO lb {res['so_lb']:.1f} ub {res['so_ub']:.1f} (gap {res['rel_gap']:.1e}, {res['iterations']} it) "
              f"| UE baseline {res['baseline_tstt']:.1f} | travel floor per epoch {res['travel_floor_per_epoch']/1e6:.3f} M")


if __name__ == '__main__':
    main()
