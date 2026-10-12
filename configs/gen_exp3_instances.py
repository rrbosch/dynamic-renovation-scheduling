"""Exp-3 instance suite — Anaheim gamma/Markov twins (EXPERIMENTS.md W8, PAPER_PLAN #9).

Eight instances: N in {20, 40, 80, 150} x degradation in {gamma-Wiener, markov}.
Twins share EVERYTHING except the `dynamics` block (and the markov twin's d_init
snapped to the 4-state grid), so gamma-vs-markov is a paired comparison.

Asset selection (user-decided 2026-08-31, replaces Exp-2's synergy/corridor/
dispersed rules; candidate set narrowed 2026-09-29, decision #16):
  0. candidates = the INTERIOR FREEWAY ARTERIES: links of the top speed class
     of the TNTP file (Anaheim: 4842 ft/min = 55 mph, capacity 7200-9000 veh/h)
     that are NOT bridges of the through-road graph (all links minus centroid
     connectors). The 14 freeway bridges are the stubs through which the freeway
     leaves the study area: closing one to 5 % capacity forces the whole
     gateway flow through a 20x overloaded link and the BPR term explodes
     (15-148 B per epoch vs 0.4-5 M for an interior link), so every policy —
     the perfect-information floor included — abandoned them for the whole
     horizon and risk was 60-95 % of every cost. Those stubs are not a
     scheduling decision the agency faces. (Rule verified 2026-09-29: the 14
     through-graph bridges are exactly the 14 freeway-class hubs, no false
     positives; RL Paper/notes/cost-model-risk-rule-2026-09-29.md);
  1. merge chains — wherever two bidirectional links meet in a node with only
     those two links (degree-2 pass-through, no route choice), they form ONE
     asset (renovated as one project; closes all member edges);
  2. rank all candidate assets by baseline (traffic volume)^2 / capacity, with
     volume = the UE flow on the unclosed network summed over both directions
     (chain: mean over members) and capacity = both directions (chain:
     bottleneck = min over members);
  3. take the top N down the list (N = 150 needs 149 arteries + the best
     arterial-class link).
Zone-centroid connector links (an endpoint < first_thru_node) are never
candidates and never merge partners (TNTP artifacts, not physical roads).

Generation changes vs Exp-2 (user-decided 2026-08-31):
  - sigma_h = 0 (ren_noise_cv = 0): renovation-duration variance removed. The
    markov twin then uses deterministic drift renovation too (env/mdp.py).
  - markov twin: dynamics='markov', hazard='escalating' (p(y) = x*2^y, i.e.
    x/2x/4x/8x over 4 states, x calibrated to e_fail — env/degradation.py).
Everything else mirrors the Exp-2 Anaheim family (same e_fail-per-N ladder,
horizon, costs, risk parameters — values baked below with provenance).

Run:  python configs/gen_exp3_instances.py        (writes instances/instance_exp3_*.json)
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np

import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from env.network import load_anaheim                      # noqa: E402
from env.tap import make_tap                              # noqa: E402
from experiments.build_synergy_instance import auto_lo    # noqa: E402

SEED = 0
SIZES = (20, 40, 80, 150)
# Per-N scalars mirrored from the Exp-2 Anaheim instances (user-approved family,
# decision #8: e_fail ladder keeps expected concurrency ~3-3.5; lengths_mean
# from that round's workload calibration).
PER_N = {
    20:  {'e_fail': 14.0,  't_tail': 14.0, 'lengths_mean': 795.0},
    40:  {'e_fail': 31.0,  't_tail': 20.0, 'lengths_mean': 795.0},
    80:  {'e_fail': 65.0,  't_tail': 20.0, 'lengths_mean': 795.0},
    150: {'e_fail': 120.0, 't_tail': 20.0, 'lengths_mean': 535.0},
}
# traffic_cost_factor = 10 (2026-09-29, decision #16): the TAP assigns ONE
# modelled peak hour (Anaheim OD: 105k trips/h) and the cost formula counts it
# once per day (x dt x 365); a day carries roughly ten peak-hour equivalents
# (AADT ~ 10 x peak-hour volume), so 10 is the daily expansion factor, not a
# tuning fudge. With interior arteries only (closure travel per renovation
# 0.1-0.8 x construction cost at factor 1) it makes travel the dominant term:
# first-order travel share 67 / 66 / 59 / 53 % at N = 20 / 40 / 80 / 150.
SCALARS = dict(years=80.0, dt=0.5, gamma=0.97, d_fail=1.0, eta_ren=0.05,
               eta_load=0.5, delta_repair=0.1, vot=10.76,
               traffic_cost_factor=10.0, risk_base=10_000.0,
               restrict_degrad_multiplier=0.9)
ALPHA0 = 0.8
LENGTHS_CV = 0.3
FAIL_TARGET = 0.82
D_INIT_HI = 0.85
MARKOV_STATES = 4
REN_BASE_WEEKS = 10.0     # E[ren duration] = (10 + L/5) weeks (generate_instance.py)


def _chain_components(net):
    """Merge degree-2 chains; return (components, per-link volume/capacity).

    A component is an ordered list of bidirectional-link indices. Only
    candidate links (no centroid-connector endpoint) are eligible; a merge
    happens at a node with total link-degree exactly 2 (over ALL links) whose
    two incident links are both candidates.
    """
    links = net.link_edges                    # (L, K) directed edges per link
    ends = net.edge_list[links[:, 0]]         # (L, 2) endpoint nodes (fwd dir)
    first_thru = net.first_thru_node
    L = len(links)
    candidate = (ends >= first_thru).all(axis=1)

    deg = np.zeros(net.n_nodes, dtype=int)
    incident: dict[int, list[int]] = {}
    for l, (a, b) in enumerate(ends):
        for v in (int(a), int(b)):
            deg[v] += 1
            incident.setdefault(v, []).append(l)

    parent = list(range(L))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    n_merge_nodes = 0
    for v in range(first_thru, net.n_nodes):
        if deg[v] == 2:
            l1, l2 = incident[v]
            if l1 != l2 and candidate[l1] and candidate[l2]:
                union(l1, l2)
                n_merge_nodes += 1

    groups: dict[int, list[int]] = {}
    for l in range(L):
        if candidate[l]:
            groups.setdefault(find(l), []).append(l)

    # order each multi-link component along its path (walk from an endpoint)
    def order_chain(members):
        if len(members) == 1:
            return members
        mset = set(members)
        adj: dict[int, list[int]] = {m: [] for m in members}
        for v, ls in incident.items():
            ls2 = [l for l in ls if l in mset]
            if len(ls2) == 2 and deg[v] == 2:
                adj[ls2[0]].append(ls2[1])
                adj[ls2[1]].append(ls2[0])
        start = next(m for m in members if len(adj[m]) <= 1)
        out, prev = [start], None
        while len(out) < len(members):
            nxt = [x for x in adj[out[-1]] if x != prev]
            if not nxt:
                break
            prev = out[-1]
            out.append(nxt[0])
        return out if len(out) == len(members) else members

    components = [order_chain(m) for m in groups.values()]
    return components, n_merge_nodes


def _link_speeds(net) -> np.ndarray:
    """Free-flow speed per bidirectional link (forward edge), from the TNTP
    file's speed column (Anaheim: 2640 / 3960 / 4842 ft/min = 30 / 45 / 55 mph)."""
    path = ROOT / 'env' / 'data' / 'Anaheim_net.tntp'
    spd = {}
    for line in open(path):
        if line.startswith('~') or line.startswith('<') or not line.strip():
            continue
        p = line.replace(';', '').split()
        if len(p) < 10:
            continue
        spd[(int(p[0]) - 1, int(p[1]) - 1)] = float(p[7])
    ends = net.edge_list[net.link_edges[:, 0]]
    return np.array([spd[(int(a), int(b))] for a, b in ends])


def _through_bridges(net) -> set:
    """Bidirectional links that are bridges of the through-road graph (every
    link whose endpoints are both thru nodes; centroid connectors excluded).
    Removing one disconnects the through network: these are the stubs by which
    a road leaves the study area. Tarjan lowpoint DFS, iterative."""
    ends = net.edge_list[net.link_edges[:, 0]]
    ft = net.first_thru_node
    adj: dict[int, list[tuple[int, int]]] = {}
    for l, (a, b) in enumerate(ends):
        a, b = int(a), int(b)
        if a < ft or b < ft or a == b:
            continue
        adj.setdefault(a, []).append((b, l))
        adj.setdefault(b, []).append((a, l))
    disc, low = {}, {}
    bridges: set[int] = set()
    t = 0
    for root in adj:
        if root in disc:
            continue
        disc[root] = low[root] = t; t += 1
        stack = [(root, -1, iter(adj[root]))]
        while stack:
            v, pl, it = stack[-1]
            advanced = False
            for w, l in it:
                if l == pl:
                    continue
                if w not in disc:
                    disc[w] = low[w] = t; t += 1
                    stack.append((w, l, iter(adj[w])))
                    advanced = True
                    break
                low[v] = min(low[v], disc[w])
            if not advanced:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.add(pl)
    return bridges


def _artery_candidates(net, components):
    """Filter components to the interior freeway arteries (decision #16):
    every member link in the top speed class and none a through-graph bridge.
    Returns (kept components, info dict)."""
    spd = _link_speeds(net)
    # top speed class AMONG CANDIDATE links (centroid connectors are faster
    # in the TNTP file but are never candidates)
    top = float(max(spd[l] for comp in components for l in comp))
    bridges = _through_bridges(net)
    kept, n_fw, n_br = [], 0, 0
    for comp in components:
        fw = all(spd[l] == top for l in comp)
        br = any(l in bridges for l in comp)
        n_fw += fw
        n_br += fw and br
        if fw and not br:
            kept.append(comp)
    return kept, {'top_speed': top, 'n_freeway_class': n_fw,
                  'n_freeway_bridges': n_br, 'n_arteries': len(kept)}


def _scores(net, components):
    """Baseline-UE criticality score per component: (volume)^2 / capacity."""
    tap = make_tap(net)
    flows = tap.solve(net.nominal_capacities)
    links = net.link_edges
    link_vol = np.array([float(flows[links[l]].sum()) for l in range(len(links))])
    link_cap = np.array([float(net.nominal_capacities[links[l]].sum())
                         for l in range(len(links))])
    # self-paired one-way links list the same edge twice -> halve the double count
    dup = links[:, 0] == links[:, 1]
    link_vol[dup] /= 2.0
    link_cap[dup] /= 2.0
    out = []
    for comp in components:
        v = float(np.mean(link_vol[comp]))          # common chain flow
        c = float(np.min(link_cap[comp]))           # bottleneck capacity
        out.append(v * v / c if c > 0 else 0.0)
    return np.asarray(out)


def _build_instance(n, comps_sorted, rng, markov: bool):
    p = PER_N[n]
    sel = comps_sorted[:n]
    e_fail = p['e_fail']

    # lengths: one lognormal draw per member link, asset length = sum (merged
    # chains are longer projects -> longer renovations, higher costs)
    sigma_log = np.sqrt(np.log(1.0 + LENGTHS_CV ** 2))
    mu_log = np.log(p['lengths_mean']) - 0.5 * sigma_log ** 2
    lengths = np.array([
        float(np.sum(rng.lognormal(mu_log, sigma_log, size=len(comp))))
        for comp in sel])
    e_ren_years = (REN_BASE_WEEKS + lengths / 5.0) / 52.0
    mu_h = 1.0 / e_ren_years
    sigma_h = np.zeros(n)                      # de-varianced renovation (W8)

    lo = auto_lo(FAIL_TARGET, SCALARS['years'], ALPHA0, e_fail)
    d_sorted = np.sort(rng.uniform(lo, D_INIT_HI, n))
    d_init = d_sorted[rng.permutation(n)]      # staggered, randomly assigned
    if markov:
        # snap to the 4-state grid (nearest state, never the failed state)
        d_init = np.minimum(np.round(d_init * MARKOV_STATES) / MARKOV_STATES,
                            (MARKOV_STATES - 1) / MARKOV_STATES)

    inst = {
        'schema_version': 5,
        'n_assets': n,
        'network': 'anaheim',
        'generation_seed': SEED,
        'd_init': d_init.tolist(),
        'alpha0': [ALPHA0] * n,
        'beta': [ALPHA0 * e_fail] * n,
        'mu_h': mu_h.tolist(),
        'sigma_h': sigma_h.tolist(),
        'asset_lengths_m': lengths.tolist(),
        'c_ren': (50_000.0 * lengths).tolist(),
        'c_rep': (25_000.0 * lengths).tolist(),
        'restrict_degrad_multiplier': SCALARS['restrict_degrad_multiplier'],
        'asset_links': [c[0] if len(c) == 1 else list(map(int, c)) for c in sel],
        'years': SCALARS['years'],
        'dt': SCALARS['dt'],
        'T_tail': p['t_tail'],
        'gamma': SCALARS['gamma'],
        'd_fail': SCALARS['d_fail'],
        'eta_ren': SCALARS['eta_ren'],
        'eta_load': SCALARS['eta_load'],
        'delta_repair': SCALARS['delta_repair'],
        'vot': SCALARS['vot'],
        'traffic_cost_factor': SCALARS['traffic_cost_factor'],
        'risk_base': SCALARS['risk_base'],
        'allow_repair': True,
        'allow_restrict': True,
        'instance_id': str(uuid.uuid4()),
    }
    if markov:
        inst['dynamics'] = 'markov'
        inst['markov_hazard'] = 'escalating'
        inst['markov_n_states'] = MARKOV_STATES
    n_merged = sum(1 for c in sel if len(c) > 1)
    inst['comments'] = {
        'suite': 'exp3 (W8, decision #9)',
        'selection': 'top-N baseline (volume)^2/capacity among INTERIOR FREEWAY '
                     'ARTERIES (top speed class minus through-graph bridges, '
                     'decision #16 2026-09-29), degree-2 chains merged',
        'candidate_set': getattr(_build_instance, 'selection_info', None),
        'n_merged_assets': n_merged,
        'members_max': max(len(c) for c in sel),
        'e_fail_mean': e_fail, 'alpha0_mean': ALPHA0,
        'lengths_mean_m': p['lengths_mean'], 'lengths_cv': LENGTHS_CV,
        'ren_noise_cv': 0.0, 'd_init_range': [float(lo), D_INIT_HI],
        'd_init_markov_snapped': bool(markov),
        'per_N_scalars_from': 'Exp-2 Anaheim family (instance_ana*.json)',
    }
    return inst


def main():
    net = load_anaheim(asset_links=[0])       # full network structures
    comps, n_merge_nodes = _chain_components(net)
    print(f"{len(comps)} candidate assets after merging "
          f"({n_merge_nodes} degree-2 merge nodes; "
          f"{sum(1 for c in comps if len(c) > 1)} multi-link chains, "
          f"longest {max(len(c) for c in comps)})")
    arteries, info = _artery_candidates(net, comps)
    print(f"interior freeway arteries: {info['n_arteries']} of {info['n_freeway_class']} "
          f"freeway-class assets ({info['n_freeway_bridges']} through-graph bridges "
          f"excluded; top speed {info['top_speed']:.0f} ft/min)")
    scores = _scores(net, comps)
    art_ids = {id(c) for c in arteries}
    order = [int(i) for i in np.argsort(-scores) if id(comps[int(i)]) in art_ids]
    comps_sorted = [comps[i] for i in order]
    if len(comps_sorted) < max(SIZES):
        # N = 150 > 149 arteries: top up with the best non-bridge links of the
        # next speed class (arterials), still ranked by V^2/C
        spd = _link_speeds(net)
        second = max(float(spd[l]) for c in comps for l in c if spd[l] < info['top_speed'])
        bridges = _through_bridges(net)
        extra = [int(i) for i in np.argsort(-scores)
                 if id(comps[int(i)]) not in art_ids
                 and all(spd[l] == second for l in comps[int(i)])
                 and not any(l in bridges for l in comps[int(i)])]
        need = max(SIZES) - len(comps_sorted)
        print(f"topping up N={max(SIZES)} with {need} arterial-class asset(s) "
              f"({second:.0f} ft/min)")
        comps_sorted += [comps[i] for i in extra[:need]]
        info['n_arterial_topup'] = need
    if len(comps_sorted) < max(SIZES):
        raise SystemExit(f"only {len(comps_sorted)} candidates < N={max(SIZES)}")
    _build_instance.selection_info = info

    import argparse
    ap = argparse.ArgumentParser(description='Exp-3 Anaheim instance family')
    ap.add_argument('--allow-structural-fail', action='store_true',
                    help='write instances even when the structural audit (zone cuts, parameters) fails')
    args = ap.parse_args()

    out_dir = ROOT / 'instances'
    failed = []
    for n in SIZES:
        for markov in (False, True):
            rng = np.random.default_rng(SEED + n)   # twins share the rng seed
            inst = _build_instance(n, comps_sorted, rng, markov)
            name = f"instance_exp3_ana{n}{'_mk' if markov else ''}.json"
            (out_dir / name).write_text(json.dumps(inst, indent=2) + '\n')
            tag = 'markov/escalating' if markov else 'gamma_wiener'
            print(f"wrote {name}  ({tag}, e_fail={PER_N[n]['e_fail']}y, "
                  f"{inst['comments']['n_merged_assets']} merged assets)")
            # 2026-10-12: structural acceptance audit (experiments/instance_audit.py C1/C2):
            # no asset and no PAIR of assets may split the zones (the exp4 collapse),
            # every asset fails within the horizon, renovations finish, sane concurrency.
            from experiments.instance_audit import structural_audit
            rep = structural_audit(out_dir / name, inst=inst)
            rep.print()
            if rep.worst == 'FAIL':
                failed.append(name)
    # decision #15 (2026-09-29): the per-asset closure-anchored risk base needs
    # 2N exact TAP solves per instance and is written afterwards:
    print('now run:  python experiments/apply_risk_rule.py --all-exp3   '
          '(per-asset risk_base_per_asset, decision #15), then '
          'python experiments/instance_audit.py --all-exp3 --episodes 2 --clairvoyant')
    if failed and not args.allow_structural_fail:
        raise SystemExit(f"structural audit FAILED for {failed}: fix the candidate set "
                         f"(or pass --allow-structural-fail to keep these files)")


if __name__ == '__main__':
    main()
