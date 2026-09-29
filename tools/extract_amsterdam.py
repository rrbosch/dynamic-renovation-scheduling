"""Extract an Amsterdam Centrum cordon network for the RL codebase (Amsterdam case, step 1.1).

Source: the urbiquay repository (`URBIQUAY_DIR`, default the OneDrive Code folder) — its
`urbiquay_traffic.traffic_assignment.load_network/load_demand` read the downloaded Urban
Strategy model (links/nodes/zones/OD per mode, 07:00–09:00 morning peak). No server access.

Cordon = every road node within R metres of an endpoint of the 86 roads of the 82 Logiquay
projects; the cordon network keeps the arcs with both ends inside plus the zone connectors of
the zones whose trips start/end inside.

Cordon demand, per mode, by path tracing on the FULL network: every OD trip is routed along its
baseline shortest path (car: congested times from the stored server baseline intensities through
urbiquay's fitted volume-delay function; bike/truck: free-flow times, the server's all-or-nothing
recipe). A trip whose path touches the cordon enters at its first cordon node and leaves at its
last one; its cordon origin is its own zone if its first road node is inside, else a GATE
(pseudo-zone attached to the entry node); likewise for the destination. Trips that never touch
the cordon are dropped (their travel cannot change when a project road closes, up to rerouting
back through the cordon, which the gates fix). Demand stays per 2-hour period against the
stored capacities, the convention urbiquay's VDF (TT = FF·(1 + 0.8276 (V/C)^3.69)) was fitted on.

Output (tracked, small): env/data/amsterdam/cordon_R<R>_d<dim>.npz per mode + cordon_R<R>.json
  edge_list (E,2) RL node indices (pseudo-zones first, then road nodes), free_flow_tt (min),
  capacity (veh per stored unit; uncapacitated -> 1e7), object_id (E,) Urban Strategy road id,
  od (Z,Z) trips per 2-h period, first_thru_node = Z, zone_label (Z,), node_orig_id (n_nodes,).

Usage:
    python tools/extract_amsterdam.py --radius 750 [--dims 1 2 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
URBIQUAY = Path(os.environ.get(
    'URBIQUAY_DIR', r'C:\Users\BoschRR\OneDrive - University of Twente\Documents\Code\urbiquay'))
OUT = ROOT / 'env' / 'data' / 'amsterdam'
MODE = {1: 'car', 2: 'truck', 4: 'bike'}
BIG_CAP = 1e7


def _urbiquay():
    if str(URBIQUAY) not in sys.path:
        sys.path.insert(0, str(URBIQUAY))
    from urbiquay_traffic import traffic_assignment as ta
    return ta


def project_roads() -> dict[str, list[int]]:
    m = json.loads((URBIQUAY / 'LogiquayProjectsWP2_road_matches.json').read_text())
    return {k: [int(r) for r in v] for k, v in m['matches'].items()}


def node_xy() -> dict[int, tuple[float, float]]:
    n = pd.read_parquet(URBIQUAY / 'local_model_data' / 'nodes.parquet')
    return dict(zip(n.OBJECT_ID.astype(int), zip(n.X.astype(float), n.Y.astype(float))))


def inside_nodes(net, radius: float, roads: set[int]) -> np.ndarray:
    """Boolean per urbiquay node index: road node within `radius` m of a project-road endpoint."""
    from scipy.spatial import cKDTree
    links = pd.read_parquet(URBIQUAY / 'local_model_data' / 'links.parquet')
    L = links[links.OBJECT_ID.isin(roads)]
    xy = node_xy()
    ends = pd.concat([L.FNODE_, L.TNODE_]).astype(int).unique()
    pts = np.array([xy[n] for n in ends if n in xy])
    tree = cKDTree(pts)
    out = np.zeros(net.n_nodes, dtype=bool)
    for i, nid in enumerate(net.node_ids):
        nid = int(nid)
        if nid > 0 and nid in xy:
            d, _ = tree.query(xy[nid])
            out[i] = d <= radius
    return out


def baseline_times(net, dim: int, ta) -> np.ndarray:
    """Arc times for path tracing: car = VDF at the stored server baseline intensity of the
    arc's representative road side; bike/truck = free flow."""
    if dim != 1:
        return net.arc_fftime.copy()
    links = pd.read_parquet(URBIQUAY / 'local_model_data' / 'links.parquet')
    L = links[links.DIMENSION_ID == dim].drop_duplicates('OBJECT_ID').set_index('OBJECT_ID')
    vol = np.zeros(len(net.arc_from))
    for side in ('L', 'R'):
        m = net.arc_side == side
        vol[m] = L[f'INTENSITY_{side}'].reindex(net.arc_object_id[m]).fillna(0.0).to_numpy()
    cap = net.arc_cap
    ratio = np.where(np.isfinite(cap) & (cap > 0), vol / np.where(np.isfinite(cap), cap, 1.0), 0.0)
    return net.arc_fftime * (1.0 + ta.VDF_ALPHA * ratio ** ta.VDF_BETA)


def _walk_factory():
    from numba import njit

    @njit(cache=True)
    def walk(preds, src, sinks, inside):
        """For each sink: (entry_node, entry_is_origin_zone, exit_node, exit_is_dest_zone,
        touched, reentries). Nodes are urbiquay indices; -1 = n/a."""
        k = len(sinks)
        entry = np.full(k, -1, np.int64); exit_ = np.full(k, -1, np.int64)
        ez = np.zeros(k, np.bool_); xz = np.zeros(k, np.bool_)
        touched = np.zeros(k, np.bool_); reent = np.zeros(k, np.int64)
        for j in range(k):
            s = sinks[j]
            if s < 0 or preds[s] < 0:
                continue
            node = preds[s]                  # last road node (forward)
            last_road = node
            first_in = -1; last_in = -1; prev_in = False; changes = 0
            first_road = node
            while node != src and node >= 0:
                if inside[node]:
                    if last_in < 0:
                        last_in = node       # first inside seen walking back = last forward
                    first_in = node          # keeps updating -> first forward
                    if not prev_in:
                        changes += 1
                    prev_in = True
                else:
                    prev_in = False
                first_road = node
                node = preds[node]
            if last_in < 0:
                continue
            touched[j] = True
            reent[j] = changes - 1
            if inside[first_road]:
                ez[j] = True
            entry[j] = first_in
            if inside[last_road]:
                xz[j] = True
            exit_[j] = last_in
        return entry, ez, exit_, xz, touched, reent
    return walk


def cordon_demand(net, od: pd.DataFrame, times: np.ndarray, inside: np.ndarray, walk):
    """Aggregate trips per (cordon origin, cordon destination) endpoint pair."""
    from scipy.sparse.csgraph import dijkstra
    G = net.graph(times)
    agg: dict[tuple, float] = {}
    kept = dropped = 0.0
    reentry_trips = 0.0
    for o, grp in od.groupby('origin', sort=False):
        src = int(net.zone_nodes[int(o)]) if int(o) < len(net.zone_nodes) else -1
        if src < 0:
            dropped += grp.ReferenceTrips.sum()
            continue
        _, preds = dijkstra(G, directed=True, indices=src, return_predecessors=True)
        preds = preds.astype(np.int64)
        dests = grp.destination.to_numpy(np.int64)
        sinks = np.array([int(net.zone_sinks[d]) if d < len(net.zone_sinks) else -1 for d in dests],
                         dtype=np.int64)
        trips = grp.ReferenceTrips.to_numpy(float)
        entry, ez, exit_, xz, touched, reent = walk(preds, src, sinks, inside)
        for j in np.flatnonzero(touched):
            a = ('z', int(o)) if ez[j] else ('g', int(entry[j]))
            b = ('z', int(dests[j])) if xz[j] else ('g', int(exit_[j]))
            if a == b:
                dropped += trips[j]
                continue
            agg[(a, b)] = agg.get((a, b), 0.0) + trips[j]
            kept += trips[j]
            if reent[j] > 0:
                reentry_trips += trips[j]
        dropped += trips[~touched].sum()
    return agg, {'trips_kept': kept, 'trips_dropped': dropped, 'trips_reentering': reentry_trips}


def build_cordon(net, inside: np.ndarray, agg: dict):
    """RL-format cordon network: pseudo-zones (internal zones + gates) first, then road nodes."""
    zones = sorted({e[1] for k in agg for e in k if e[0] == 'z'})
    gates = sorted({e[1] for k in agg for e in k if e[0] == 'g'})
    labels = [f'z{z}' for z in zones] + [f'g{int(net.node_ids[g])}' for g in gates]
    Z = len(labels)
    zid = {('z', z): i for i, z in enumerate(zones)}
    zid.update({('g', g): len(zones) + i for i, g in enumerate(gates)})
    road = np.flatnonzero(inside)
    rid = {int(n): Z + i for i, n in enumerate(road)}
    SINK = None
    edges, fft, cap, oid = [], [], [], []

    def add(u, v, t_h, c, o):
        edges.append((u, v)); fft.append(t_h * 60.0)
        cap.append(c if np.isfinite(c) and c > 0 else BIG_CAP); oid.append(int(o))

    zone_of_node = {}
    for z in zones:
        zone_of_node[int(net.zone_nodes[z])] = zid[('z', z)]
        zone_of_node[int(net.zone_sinks[z])] = zid[('z', z)]
    for a, b, t, c, o in zip(net.arc_from, net.arc_to, net.arc_fftime, net.arc_cap, net.arc_object_id):
        a, b = int(a), int(b)
        if inside[a] and inside[b]:
            add(rid[a], rid[b], t, c, o)
        elif a in zone_of_node and inside[b]:
            add(zone_of_node[a], rid[b], t, c, o)          # zone connector out
        elif inside[a] and b in zone_of_node:
            add(rid[a], zone_of_node[b], t, c, o)          # zone connector in
    for g in gates:
        add(zid[('g', g)], rid[g], 1e-5, np.inf, -1)
        add(rid[g], zid[('g', g)], 1e-5, np.inf, -1)
    od = np.zeros((Z, Z))
    for (a, b), trips in agg.items():
        od[zid[a], zid[b]] += trips
    node_orig = np.concatenate([np.full(Z, -1, dtype=np.int64),
                                net.node_ids[road].astype(np.int64)])
    return {'edge_list': np.array(edges, dtype=np.int64), 'free_flow_tt': np.array(fft),
            'capacity': np.array(cap), 'object_id': np.array(oid, dtype=np.int64), 'od': od,
            'first_thru_node': Z, 'zone_label': np.array(labels), 'node_orig_id': node_orig,
            'n_nodes': Z + len(road)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--radius', type=float, default=750.0)
    ap.add_argument('--dims', type=int, nargs='+', default=[1, 2, 4])
    a = ap.parse_args()
    ta = _urbiquay()
    walk = _walk_factory()
    projects = project_roads()
    roads = {r for v in projects.values() for r in v}
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {'radius_m': a.radius, 'source': str(URBIQUAY), 'n_projects': len(projects),
            'n_project_roads': len(roads), 'period': '07:00-09:00 (2 h), stored capacities',
            'vdf': {'a': ta.VDF_ALPHA, 'b': ta.VDF_BETA}, 'modes': {}}
    for dim in a.dims:
        t0 = time.time()
        net = ta.load_network(dim)
        inside = inside_nodes(net, a.radius, roads)
        od = ta.load_demand(dim)
        times = baseline_times(net, dim, ta)
        agg, stats = cordon_demand(net, od, times, inside, walk)
        c = build_cordon(net, inside, agg)
        np.savez_compressed(OUT / f'cordon_R{int(a.radius)}_d{dim}.npz', **c)
        proj_edges = {p: [int(e) for e in np.flatnonzero(np.isin(c['object_id'], rs))]
                      for p, rs in projects.items()}
        meta['modes'][MODE[dim]] = {
            'dim': dim, 'n_nodes': int(c['n_nodes']), 'n_edges': int(len(c['edge_list'])),
            'n_zones_internal': int(sum(1 for l in c['zone_label'] if l.startswith('z'))),
            'n_gates': int(sum(1 for l in c['zone_label'] if l.startswith('g'))),
            'total_trips_full_network': float(od.ReferenceTrips.sum()), **stats,
            'projects_without_edges': sorted(p for p, e in proj_edges.items() if not e),
            'project_edges': proj_edges, 'extract_s': round(time.time() - t0, 1)}
        print(f"[{MODE[dim]}] nodes {c['n_nodes']}, edges {len(c['edge_list'])}, "
              f"zones {meta['modes'][MODE[dim]]['n_zones_internal']} + gates "
              f"{meta['modes'][MODE[dim]]['n_gates']}; trips kept {stats['trips_kept']:.0f} of "
              f"{od.ReferenceTrips.sum():.0f} ({stats['trips_reentering']:.0f} re-entering); "
              f"{time.time() - t0:.0f} s", flush=True)
    (OUT / f'cordon_R{int(a.radius)}.json').write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
