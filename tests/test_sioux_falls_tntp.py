"""TNTP Sioux Falls loader (env.network.load_sioux_falls_tntp, network key 'sioux_falls_tntp'; 2026-11-11)."""
import collections

import numpy as np
import pytest

from env.network import load_network, load_sioux_falls_tntp, sioux_falls_node_xy


def _roads(net):
    el = net.edge_list
    return [tuple(sorted((int(el[a][0]), int(el[a][1])))) for a, _b in net.link_edges]


def test_topology_and_demand():
    net = load_sioux_falls_tntp(n_assets=38)
    assert net.n_nodes == 24 and net.n_edges == 76 and len(net.link_edges) == 38
    roads = _roads(net)
    assert not [r for r, c in collections.Counter(roads).items() if c > 1]        # no duplicated road
    assert (9, 15) in roads                                                        # road 10-16 (0-indexed 9-15)
    assert net.first_thru_node == 0                                                # every node is a zone
    assert net.od_matrix.shape == (24, 24) and net.od_matrix.sum() == pytest.approx(360_600.0)
    assert np.all(np.diag(net.od_matrix) == 0)
    assert net.nominal_capacities.min() == pytest.approx(4823.951, rel=1e-4)
    assert net.nominal_capacities.max() == pytest.approx(25900.2, rel=1e-4)


def test_dispatch_and_assets():
    net = load_network('sioux_falls_tntp', asset_links=[16, 14])
    assert net.n_assets == 2
    assert set(_roads(net)[16]) == {9, 14}                                         # link 16 = road 10-15


def test_node_coordinates():
    xy = sioux_falls_node_xy()
    assert xy.shape == (24, 2)
    assert np.all(np.isfinite(xy))


def test_user_equilibrium_tstt():
    """UE total system travel time close to the published value (~7.48 million veh-min)."""
    from env.tap import make_tap
    net = load_sioux_falls_tntp(n_assets=1)
    f = np.asarray(make_tap(net, backend='algb', rel_gap_tol=1e-4).solve(net.nominal_capacities))
    tt = net.free_flow_tt * (1.0 + net.bpr_beta * (f / net.nominal_capacities) ** net.bpr_nu)
    assert float(f @ tt) == pytest.approx(7.48e6, rel=5e-3)
