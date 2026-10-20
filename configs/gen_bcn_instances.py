"""Barcelona instance family (bcn20 / bcn40 / bcn80, gamma + markov twins) — 2026-10-19.

Why Barcelona (RL Paper/notes/exp4-collapse-results-2026-10-18.md, network brainstorm
2026-10-19): a grid with ring roads and radial spines, 110 zones attached by one to
seven connectors, only 7 of 1509 interior links cut the zone set alone (Anaheim: 25 of
568), congested spines (volume/capacity up to 1.9) over a lightly loaded grid. Closures
cost real money and pairs add up but never explode (verified: 40 single closures 0.07-
2.8 % of total travel time, 40 pair closures synergy 0.8-1.13, no zone cut possible).

Asset selection = demand-weighted ROUTE COVERAGE with diminishing returns (Robbert,
2026-10-19: "assets must disrupt a large range of OD routes, not a train along one"):
  0. candidates = chain-merged bidirectional links with both endpoints thru nodes
     (gen_exp3_instances._chain_components), every member congestible (b > 0), no
     member a through-graph bridge; pool = the POOL_SIZE highest-flow candidates at
     the baseline user equilibrium;
  1. each OD pair's equilibrium route (shortest path at equilibrium costs) gives the
     route demand through every link; the value of a candidate = sum over the OD
     routes through it of demand / (1 + number of selected assets already on that
     route) — the first pick is the link's route flow, later picks are pushed to
     routes not yet disrupted;
  2. greedy, with hard constraints: no shared node with a selected asset (kills
     trains of consecutive links), no zone-cut pair with a selected asset
     (env/zone_pairs.n_zone_components, the exp4 collapse cause);
  3. the ordered list is nested: bcn20 = first 20, bcn40 = first 40, bcn80 = first 80.
Everything else (costs, degradation ladder per N, horizon, risk rule, twins) is the
Exp-3 Anaheim recipe (gen_exp3_instances.PER_N / SCALARS / _build_instance); asset
lengths are drawn from the same lognormal (the TNTP file has no lengths).

Run:  python configs/gen_bcn_instances.py          (writes instances/instance_bcn*.json)
then: python experiments/apply_risk_rule.py instances/instance_bcn*.json
      python experiments/instance_audit.py instances/instance_bcn*.json --episodes 2 [--clairvoyant]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from env.network import load_barcelona                     # noqa: E402
from env.tap import make_tap                               # noqa: E402
from env.zone_pairs import n_zone_components               # noqa: E402
import gen_exp3_instances as g3                            # noqa: E402

SIZES = (20, 40, 80)
POOL_SIZE = 400
TAP_GAP = 1e-3
NETWORK = 'barcelona'
# Hub screen (2026-10-19, first calibration run): one grid-connected link (250-1009, the
# 4.5-minute access of a zone cluster whose only alternative is a 2.4-minute link) cost
# 327 M EUR per epoch when closed, 163x the median — a PRACTICAL cut that the zone-component
# check cannot see. Every pick is therefore priced by a closure TAP: q = closure travel cost
# over one expected renovation (K_EPOCHS epochs) / expected c_ren, and rejected above
# HUB_Q_MAX (= the audit's C3 WARN level X_HUB_WARN; FAIL at 50).
HUB_Q_MAX = 5.0
# Maintenance cost scale (2026-10-20, Robbert: 'smallest change s.t. travel > maintenance > risk'):
# c_ren and c_rep = MAINT_COST_SCALE x the exp3 unit costs (50 k / 25 k EUR per metre). The first
# audit at scale 1 gave travel / maintenance 0.41-0.50 first-order and 0.47-0.57 under the reactive
# heuristic; the binding case (bcn80, first-order) needs a scale below 0.409. 0.37 keeps a 10 %
# margin there, one factor for the whole ladder (equal cost per metre across rungs). Risk stays
# below maintenance for any scale above 0.10. The hub screen below stays on the UNSCALED reference
# construction cost so the asset selection is identical to the scale-1 ladder.
MAINT_COST_SCALE = 0.37
K_EPOCHS = 8                                          # decision #15 k_years 4 / dt 0.5
C_REN_EXPECTED = 50_000.0 * g3.PER_N[max(SIZES)]['lengths_mean']   # EUR, lengths_mean 795 m; reference,
                                                                   # deliberately NOT x MAINT_COST_SCALE


def _closure_cost_per_epoch(net, tap, base_tt_flow, edges):
    """Travel cost (EUR per epoch) of running the given directed edges at eta_ren capacity,
    the env's formula: tcf * vot * extra vehicle-hours * dt * 365 (env/mdp.py)."""
    caps = net.nominal_capacities.copy()
    caps[edges] *= g3.SCALARS['eta_ren']
    f = tap.solve(caps)
    ratio = np.where(caps > 0, f / caps, 0.0)
    tt = net.free_flow_tt * (1.0 + net.bpr_beta * ratio ** np.asarray(net.bpr_nu))
    extra_veh_hours = (float(tt @ f) - base_tt_flow) / 60.0
    s = g3.SCALARS
    return s['traffic_cost_factor'] * s['vot'] * extra_veh_hours * s['dt'] * 365.0


def _equilibrium_routes(net, flows):
    """(M, od_demand): M[e, k] = demand of OD pair k if directed edge e lies on its
    shortest path at equilibrium costs (TNTP first-thru rule honoured)."""
    a, b = net.edge_list[:, 0], net.edge_list[:, 1]
    n, E = net.n_nodes, net.n_edges
    od = net.od_matrix; nz = od.shape[0]
    ft = int(net.first_thru_node)
    ratio = np.where(net.nominal_capacities > 0, flows / net.nominal_capacities, 0.0)
    costs = net.free_flow_tt * (1.0 + net.bpr_beta * ratio ** np.asarray(net.bpr_nu))
    od_pairs = [(o, j) for o in range(nz) for j in range(nz) if od[o, j] > 0]
    idx = {k: i for i, k in enumerate(od_pairs)}
    M = lil_matrix((E, len(od_pairs)))
    thru = a >= ft
    for o in range(nz):
        if od[o].sum() <= 0:
            continue
        keep = thru | (a == o)
        G = csr_matrix((costs[keep] + 1e-12, (a[keep], b[keep])), shape=(n, n))
        eidx = np.where(keep)[0]
        _dist, pred = dijkstra(G, directed=True, indices=o, return_predecessors=True)
        key = {}
        for e in eidx:
            key.setdefault((int(a[e]), int(b[e])), int(e))
        for j in range(nz):
            if od[o, j] <= 0:
                continue
            v = j
            while pred[v] >= 0:
                e = key.get((int(pred[v]), v))
                if e is not None:
                    M[e, idx[(o, j)]] = od[o, j]
                v = int(pred[v])
    dem = np.array([od[o, j] for o, j in od_pairs])
    return M.tocsr(), dem


def select_assets(net, n_max: int = max(SIZES), pool_size: int = POOL_SIZE, verbose=True):
    """Ordered (nested) candidate assets; each is a list of bidirectional-link indices
    (a chain-merged component). Returns (components, info)."""
    comps, n_merge = g3._chain_components(net)
    bridges = g3._through_bridges(net)
    links = net.link_edges
    cong = net.nominal_capacities < 1e8
    pool = [c for c in comps if not any(l in bridges for l in c)
            and all(cong[links[l]].all() for l in c)]
    tap = make_tap(net, backend='fast', rel_gap_tol=TAP_GAP)
    flows = tap.solve(net.nominal_capacities)
    link_vol = np.array([float(flows[links[l]].sum()) for l in range(len(links))])
    dup = links[:, 0] == links[:, 1]
    link_vol[dup] /= 2.0
    comp_vol = {id(c): float(np.mean(link_vol[c])) for c in pool}
    pool.sort(key=lambda c: -comp_vol[id(c)])
    pool = pool[:pool_size]
    M, dem = _equilibrium_routes(net, flows)
    ends = net.edge_list[links[:, 0]]

    def edges_of(c):
        return [int(e) for l in c for e in links[l]]

    def nodes_of(c):
        return {int(x) for l in c for x in ends[l]}

    cov = {id(c): np.asarray((M[edges_of(c)].sum(axis=0) > 0)).ravel() for c in pool}
    base = n_zone_components(net, [])
    ratio0 = np.where(net.nominal_capacities > 0, flows / net.nominal_capacities, 0.0)
    base_tt_flow = float((net.free_flow_tt * (1.0 + net.bpr_beta * ratio0 ** np.asarray(net.bpr_nu))) @ flows)
    cnt = np.zeros(len(dem))
    selected, used, rej_node, rej_pair, rej_hub, q_sel, hubs = [], set(), 0, 0, 0, [], []
    priced: dict[int, float] = {}
    while len(selected) < n_max:
        cands = sorted(((float(np.sum(dem[cov[id(c)]] / (1.0 + cnt[cov[id(c)]]))), i, c)
                        for i, c in enumerate(pool) if id(c) not in {id(s) for s in selected}),
                       key=lambda x: -x[0])
        pick = None
        for gain, _i, c in cands:
            if nodes_of(c) & used:
                rej_node += 1
                continue
            if any(n_zone_components(net, edges_of(c) + edges_of(s)) > base for s in selected):
                rej_pair += 1
                continue
            if id(c) not in priced:
                priced[id(c)] = _closure_cost_per_epoch(net, tap, base_tt_flow, edges_of(c))
            q = priced[id(c)] * K_EPOCHS / C_REN_EXPECTED
            if q > HUB_Q_MAX:
                rej_hub += 1
                if not any(h['links'] == [int(l) for l in c] for h in hubs):
                    hubs.append({'links': [int(l) for l in c], 'closure_M_per_epoch': priced[id(c)] / 1e6, 'q': q})
                continue
            pick = (gain, c, q)
            break
        if pick is None:
            break
        gain, c, q = pick
        selected.append(c)
        q_sel.append(float(q))
        used |= nodes_of(c)
        cnt += cov[id(c)]
    info = {'n_candidates': len(comps), 'n_merge_nodes': n_merge, 'n_through_bridges': len(bridges),
            'pool_size': len(pool), 'pool_flow_floor': comp_vol[id(pool[-1])],
            'rejected_shared_node': rej_node, 'rejected_cut_pair': rej_pair, 'rejected_hub': rej_hub,
            'hub_q_max': HUB_Q_MAX, 'hubs_rejected': hubs,
            'q_closure_over_renovation': q_sel,
            'route_demand_covered': {}, 'tap_gap': TAP_GAP}
    for N in SIZES:
        cn = np.zeros(len(dem))
        for c in selected[:N]:
            cn += cov[id(c)]
        info['route_demand_covered'][N] = float(np.sum(dem[cn > 0]) / dem.sum())
    if verbose:
        print(f"{len(comps)} candidates ({n_merge} merge nodes), {len(bridges)} through-graph bridges, "
              f"pool {len(pool)} (flow floor {info['pool_flow_floor']:.0f} veh/h); selected {len(selected)}; "
              f"rejected: shared node {rej_node}, cut pair {rej_pair}, hub (q > {HUB_Q_MAX}) {rej_hub}; "
              f"q of selected: p50 {np.median(q_sel):.2f} max {max(q_sel):.2f}; route demand covered "
              + ', '.join(f'N={N}: {100 * v:.0f} %' for N, v in info['route_demand_covered'].items()))
        for h in hubs:
            print(f"  hub rejected: links {h['links']} closure {h['closure_M_per_epoch']:.0f} M/epoch q {h['q']:.1f}")
    return selected, info


def build_instance(n, selected, markov: bool):
    rng = np.random.default_rng(g3.SEED + n)       # twins share the rng seed, as in exp3
    inst = g3._build_instance(n, selected, rng, markov)
    inst['network'] = NETWORK
    inst['c_ren'] = [MAINT_COST_SCALE * x for x in inst['c_ren']]
    inst['c_rep'] = [MAINT_COST_SCALE * x for x in inst['c_rep']]
    inst['comments'].update({
        'suite': 'bcn (Barcelona family, 2026-10-19)',
        'selection': 'greedy demand-weighted route coverage with diminishing returns over the '
                     'equilibrium routes; no shared node, no zone-cut pair, no through-graph '
                     'bridge, congestible chain-merged links only (configs/gen_bcn_instances.py)',
        'candidate_set': getattr(build_instance, 'selection_info', None),
        'lengths_note': 'TNTP Barcelona has no link lengths: lognormal draw as in exp3',
        'maint_cost_scale': MAINT_COST_SCALE,
        'maint_cost_note': 'c_ren / c_rep = scale x 50 k / 25 k EUR per metre: travel > maintenance > risk '
                           '(2026-10-20; binding case bcn80 first-order needs scale < 0.409)',
    })
    return inst


def main():
    ap = argparse.ArgumentParser(description='Barcelona instance family')
    ap.add_argument('--allow-structural-fail', action='store_true')
    args = ap.parse_args()
    net = load_barcelona(asset_links=[0])
    selected, info = select_assets(net)
    if len(selected) < max(SIZES):
        raise SystemExit(f'only {len(selected)} assets selected < {max(SIZES)}')
    build_instance.selection_info = info
    out_dir = ROOT / 'instances'
    failed = []
    from experiments.instance_audit import structural_audit
    for n in SIZES:
        for markov in (False, True):
            inst = build_instance(n, selected, markov)
            name = f"instance_bcn{n}{'_mk' if markov else ''}.json"
            (out_dir / name).write_text(json.dumps(inst, indent=2) + '\n')
            print(f"wrote {name} ({'markov/escalating' if markov else 'gamma_wiener'}, "
                  f"{inst['comments']['n_merged_assets']} merged assets)")
            rep = structural_audit(out_dir / name, inst=inst)
            rep.print()
            # the per-asset risk rule (decision #15) is written by apply_risk_rule.py afterwards
            if any(c['status'] == 'FAIL' and c['check'] != 'C2 risk rule present' for c in rep.checks):
                failed.append(name)
    print('now run:  python experiments/apply_risk_rule.py instances/instance_bcn*.json   then '
          'python experiments/instance_audit.py instances/instance_bcn*.json --episodes 2 --clairvoyant')
    if failed and not args.allow_structural_fail:
        raise SystemExit(f'structural audit FAILED for {failed}')


if __name__ == '__main__':
    main()
