"""Offline validation of the Amsterdam cordon (Amsterdam case, step 1.5; no server access).

References:
  * urbiquay's local full-network TrafficSim, single-project closures (CSV from the sweep:
    project, d_tt_car, d_tt_bike, d_tt_truck, d_vlh_car in veh-h per 2-h period);
  * the stored server baseline intensities (links.parquet INTENSITY_L/R) for baseline car flows.
Cordon model: car = our FastTAP (Frank-Wolfe, urbiquay VDF 0.8276/3.69, rel. gap 1e-3) on the
cordon network with the cordon OD; bike/truck = all-or-nothing on free-flow times (server recipe).
A closure sets the project's arcs to eta x capacity (car; eta = 1e-3 ~ removal) or removes them
(bike/truck), mirroring TrafficSim's default removal.

Usage:
    python tools/validate_amsterdam_cordon.py --radius 750 --sweep <trafficsim_single82.csv> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'env' / 'data' / 'amsterdam'


def load_extract(radius, dim):
    d = np.load(DATA / f'cordon_R{int(radius)}_d{dim}.npz', allow_pickle=False)
    return {k: d[k] for k in d.files}


def car_network(c):
    from env.network import NetworkData
    el = c['edge_list']
    return NetworkData(n_edges=len(el), n_nodes=int(c['n_nodes']), n_assets=1, edge_list=el,
                       od_matrix=c['od'], free_flow_tt=c['free_flow_tt'],
                       nominal_capacities=c['capacity'], asset_indices=np.array([0]),
                       bpr_beta=0.8276, bpr_nu=3.69, first_thru_node=int(c['first_thru_node']))


def total_time_min(net, flows, caps):
    t = net.free_flow_tt * (1.0 + net.bpr_beta * (flows / np.maximum(caps, 1e-9)) ** net.bpr_nu)
    return float(np.sum(flows * t))


def aon_total_hours(c, removed: np.ndarray | None):
    """Sum over OD of trips x shortest free-flow path time (h); removed arcs excluded."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    el, fft, od = c['edge_list'], c['free_flow_tt'].copy(), c['od']
    keep = np.ones(len(el), bool) if removed is None else ~removed
    n = int(c['n_nodes']); Z = int(c['first_thru_node'])
    # zones may not be traversed: drop arcs INTO a zone except as the final hop, handled by
    # running Dijkstra on a graph where zone nodes have no outgoing arcs except from the source
    tot = 0.0; unreachable = 0.0
    for o in np.flatnonzero(od.sum(1) > 0):
        m = keep & ((el[:, 0] >= Z) | (el[:, 0] == o))
        G = csr_matrix((fft[m] + 1e-12, (el[m, 0], el[m, 1])), shape=(n, n))
        dist = dijkstra(G, directed=True, indices=int(o))
        d = dist[:Z]
        row = od[o]
        ok = np.isfinite(d) & (row > 0)
        tot += float(np.sum(row[ok] * d[ok])) / 60.0
        unreachable += float(row[(~np.isfinite(d)) & (row > 0)].sum())
    return tot, unreachable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--radius', type=float, default=750.0)
    ap.add_argument('--sweep', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--eta', type=float, default=1e-3)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DATA / f'cordon_R{int(a.radius)}.json').read_text())
    sweep = pd.read_csv(a.sweep).set_index('project')
    from env.tap import make_tap

    # ---- car: FastTAP on the cordon
    car = load_extract(a.radius, 1)
    net = car_network(car)
    tap = make_tap(net, backend='fast', rel_gap_tol=1e-3)
    caps0 = net.nominal_capacities.copy()
    t0 = time.time(); f0 = tap.solve(caps0); t_base = time.time() - t0
    T0 = total_time_min(net, f0, caps0)
    # baseline flows vs stored server intensities, per road (both directions summed)
    U = Path(meta['source'])
    links = pd.read_parquet(U / 'local_model_data' / 'links.parquet')
    srv = links[links.DIMENSION_ID == 1].groupby('OBJECT_ID')[['INTENSITY_L', 'INTENSITY_R']].sum().sum(axis=1)
    ours = pd.Series(f0).groupby(car['object_id']).sum()
    ours = ours[ours.index > 0]
    j = pd.concat([ours.rename('cordon'), srv.rename('server')], axis=1, join='inner')
    j = j[(j.server > 0) | (j.cordon > 0)]
    base_corr = float(np.corrcoef(j.cordon, j.server)[0, 1])
    j.to_csv(out / 'baseline_flows_vs_server.csv')

    # ---- bike / truck extracts
    ext = {dim: load_extract(a.radius, dim) for dim in (2, 4) if (DATA / f'cordon_R{int(a.radius)}_d{dim}.npz').exists()}
    base_aon = {dim: aon_total_hours(c, None)[0] for dim, c in ext.items()}

    rows = []
    for p in sweep.index:
        roads = json.loads(sweep.loc[p, 'roads'])
        r = {'project': p}
        m = np.isin(car['object_id'], roads)
        caps = caps0.copy(); caps[m] *= a.eta
        t1 = time.time(); f = tap.solve(caps); r['car_solve_s'] = time.time() - t1
        r['cordon_d_tt_car'] = (total_time_min(net, f, caps) - T0) / 60.0
        r['n_car_arcs'] = int(m.sum())
        for dim, c in ext.items():
            mm = np.isin(c['object_id'], roads)
            tot, unr = aon_total_hours(c, mm) if mm.any() else (base_aon[dim], 0.0)
            key = 'bike' if dim == 4 else 'truck'
            r[f'cordon_d_tt_{key}'] = tot - base_aon[dim]
            r[f'cordon_unreachable_{key}'] = unr
        for k in ('d_tt_car', 'd_tt_bike', 'd_tt_truck', 'd_vlh_car'):
            r[f'ts_{k}'] = float(sweep.loc[p, k])
        rows.append(r)
        print(p, {k: round(v, 2) for k, v in r.items() if isinstance(v, float)}, flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / 'closures_cordon_vs_trafficsim.csv', index=False)

    def cmp(a_, b_):
        x, y = df[a_].to_numpy(float), df[b_].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        sp = float(pd.Series(x).rank().corr(pd.Series(y).rank()))
        sign = float(np.mean(np.sign(np.round(x, 3)) == np.sign(np.round(y, 3))))
        return {'pearson': float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None,
                'spearman': sp, 'sign_agreement': sign,
                'sum_cordon': float(x.sum()), 'sum_ref': float(y.sum()),
                'median_cordon': float(np.median(x)), 'median_ref': float(np.median(y))}
    summary = {'radius_m': a.radius, 'car_nodes': int(net.n_nodes), 'car_edges': int(net.n_edges),
               'car_baseline_solve_s': round(t_base, 2),
               'car_closure_solve_s_median': float(df.car_solve_s.median()),
               'baseline_flow_corr_vs_server': base_corr, 'n_roads_compared': int(len(j)),
               'car': cmp('cordon_d_tt_car', 'ts_d_tt_car')}
    for key in ('bike', 'truck'):
        if f'cordon_d_tt_{key}' in df:
            summary[key] = cmp(f'cordon_d_tt_{key}', f'ts_d_tt_{key}')
    (out / 'validation_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
