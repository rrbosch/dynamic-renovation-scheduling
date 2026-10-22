"""Certified travel floor (experiments/so_bound.py, syn3 2026-10-20)."""
from __future__ import annotations

import numpy as np

from env.network import load_sioux_falls
from env.tap import FastTAP, _bpr_times
from experiments.so_bound import so_lower_bound


def _tstt(net, flows, caps):
    return float(np.dot(flows, _bpr_times(flows, caps, net.free_flow_tt, net.bpr_beta, net.bpr_nu)))


def test_so_bound_brackets_and_lies_below_every_cut_equilibrium():
    net = load_sioux_falls(n_assets=4)
    so = so_lower_bound(net, rel_gap=1e-6, max_iter=4000)
    assert so['so_lb'] <= so['so_ub'] + 1e-6
    assert so['rel_gap'] < 1e-3
    tap = FastTAP(net, rel_gap_tol=1e-4)
    nominal = np.asarray(net.nominal_capacities, float)
    ue = _tstt(net, tap.solve(nominal), nominal)
    assert so['so_ub'] <= ue + 1e-6 * ue                  # the system optimum is never worse than UE
    rng = np.random.default_rng(0)
    for _ in range(5):                                    # any capacity cut, any feasible flow: TSTT >= SO_lb
        caps = nominal.copy()
        cut = rng.choice(len(caps), size=6, replace=False)
        caps[cut] *= rng.choice([0.05, 0.4], size=6)
        f = tap.solve(caps)
        assert _tstt(net, f, caps) >= so['so_lb'] - 1e-6 * abs(so['so_lb'])


def test_so_bound_accepts_per_link_exponents():
    """Barcelona-style per-link BPR exponents (an (E,) array) give a valid bracket too."""
    import copy
    net = copy.copy(load_sioux_falls(n_assets=4))
    E = len(net.free_flow_tt)
    net.bpr_nu = np.linspace(4.0, 8.0, E)
    so = so_lower_bound(net, rel_gap=1e-5, max_iter=4000)
    assert so['so_lb'] <= so['so_ub'] + 1e-6 and so['rel_gap'] < 1e-3
