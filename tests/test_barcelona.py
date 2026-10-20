"""Barcelona network (2026-10-19): loader with per-link BPR exponent, per-edge nu in
the fast TAP, load_network dispatch, route-coverage asset selection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.network import load_barcelona, load_anaheim, load_network, _parse_tntp_net_bpr  # noqa: E402
from env.tap import make_tap  # noqa: E402


@pytest.fixture(scope='module')
def bcn():
    return load_barcelona(asset_links=[0])


def test_loader_dimensions_and_bpr_identity(bcn):
    assert (bcn.n_nodes, bcn.n_edges, len(bcn.link_edges)) == (1020, 2522, 1798)
    assert bcn.od_matrix.shape == (110, 110) and bcn.first_thru_node == 110
    assert abs(bcn.od_matrix.sum() - 184680) < 1
    _el, _fft, _c1, b, p, *_ = _parse_tntp_net_bpr(ROOT / 'env' / 'data' / 'Barcelona_net.tntp')
    nu = np.asarray(bcn.bpr_nu); caps = bcn.nominal_capacities
    cong = b > 0
    assert cong.sum() == 2522 - 565 and (caps[~cong] >= 1e8).all() and (nu[~cong] == 4.0).all()
    # beta * (f / c)^p == b * f^p  <=>  beta / c^p == b
    assert np.allclose(bcn.bpr_beta / caps[cong] ** p[cong], b[cong], rtol=1e-6)
    assert (nu[cong] == p[cong]).all() and nu.shape == (2522,)
    assert 890 < np.median(caps[cong]) < 5000 and caps[cong].max() < 2e4


def test_fast_tap_per_edge_exponent_matches_numpy_bpr_and_reference_congestion(bcn):
    tap = make_tap(bcn, backend='fast', rel_gap_tol=1e-3)
    f = tap.solve(bcn.nominal_capacities)
    assert f.shape == (2522,) and (f >= 0).all() and abs(f.sum()) > 0
    tt = bcn.free_flow_tt * (1.0 + bcn.bpr_beta * (f / bcn.nominal_capacities) ** np.asarray(bcn.bpr_nu))
    infl = tt @ f / (bcn.free_flow_tt @ f) - 1.0
    assert 0.08 < infl < 0.11          # +9.7 % with an independent FW solver at gap 1e-4 (2026-10-19)
    # the equilibrium is a user equilibrium: relative gap below tolerance under the same costs
    from env.tap import _aon_numba
    aon = _aon_numba(bcn.od_matrix, tap._row_ptr, tap._col_idx, tap._edge_id, tt,
                     bcn.n_nodes, bcn.od_matrix.shape[0], bcn.n_edges, tap._edge_tails, bcn.first_thru_node)
    assert (tt @ f - tt @ aon) / (tt @ aon) < 2e-3


def test_scalar_exponent_networks_unchanged():
    net = load_anaheim(n_assets=20)
    f_scalar = make_tap(net, backend='fast', rel_gap_tol=1e-3).solve(net.nominal_capacities)
    net.bpr_nu = np.full(net.n_edges, 4.0)
    f_array = make_tap(net, backend='fast', rel_gap_tol=1e-3).solve(net.nominal_capacities)
    assert np.allclose(f_scalar, f_array)


def test_load_network_dispatch():
    assert load_network('barcelona', asset_links=[3, 7]).n_assets == 2
    assert load_network('anaheim', n_assets=5).n_assets == 5
    with pytest.raises(ValueError):
        load_network('nowhere')


def test_renovation_scales_coefficient_not_capacity(bcn):
    """eta_ren on the recovered capacity == b * eta^-p on the TNTP coefficient."""
    e = int(np.where(bcn.nominal_capacities < 1e8)[0][0]); p = float(np.asarray(bcn.bpr_nu)[e])
    c, eta, f = bcn.nominal_capacities[e], 0.05, 1234.0
    lhs = bcn.bpr_beta * (f / (eta * c)) ** p
    b = bcn.bpr_beta / c ** p
    assert np.isclose(lhs, b * eta ** (-p) * f ** p, rtol=1e-9)


@pytest.mark.slow
def test_generator_selection_constraints(bcn):
    sys.path.insert(0, str(ROOT / 'configs'))
    import gen_bcn_instances as g
    from env.zone_pairs import n_zone_components
    sel, info = g.select_assets(bcn, n_max=24, pool_size=120, verbose=False)
    assert len(sel) == 24 and info['rejected_cut_pair'] >= 0
    # hub screen: every selected asset's closure over one renovation is below HUB_Q_MAX x c_ren
    assert len(info['q_closure_over_renovation']) == 24
    assert max(info['q_closure_over_renovation']) <= g.HUB_Q_MAX
    links = bcn.link_edges; ends = bcn.edge_list[links[:, 0]]
    nodes = [{int(x) for l in c for x in ends[l]} for c in sel]
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            assert not (nodes[i] & nodes[j])                       # no shared node
    base = n_zone_components(bcn, [])
    edges = [[int(e) for l in c for e in links[l]] for c in sel]
    for i in range(len(sel)):
        assert n_zone_components(bcn, edges[i]) == base
        for j in range(i + 1, len(sel)):
            assert n_zone_components(bcn, edges[i] + edges[j]) == base
    assert all(int(ends[l][0]) >= bcn.first_thru_node and int(ends[l][1]) >= bcn.first_thru_node
               for c in sel for l in c)                             # no zone connectors
    inst = g.build_instance(20, sel, markov=False)
    assert inst['network'] == 'barcelona' and inst['n_assets'] == 20 and len(inst['asset_links']) == 20
    assert np.allclose(inst['c_ren'], g.MAINT_COST_SCALE * 50_000.0 * np.asarray(inst['asset_lengths_m']))
    assert np.allclose(inst['c_rep'], g.MAINT_COST_SCALE * 25_000.0 * np.asarray(inst['asset_lengths_m']))
    for p in sorted(ROOT.glob('instances/instance_bcn*.json')):
        d = json.loads(p.read_text())
        assert d['network'] == 'barcelona' and len(d['asset_links']) == d['n_assets']
        assert d['comments']['maint_cost_scale'] == g.MAINT_COST_SCALE
