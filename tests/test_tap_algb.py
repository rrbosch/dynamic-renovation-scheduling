"""Algorithm B TAP backend (env/tap_algb.py, 2026-10-21)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip('numba')
from env.network import load_sioux_falls, load_barcelona   # noqa: E402
from env.tap import make_tap                                # noqa: E402
from env.tap_algb import AlgBTAP                            # noqa: E402


def _ttt(net, x, caps):
    x = np.maximum(x, 0.0)
    return float((net.free_flow_tt * (1.0 + net.bpr_beta * (x / caps) ** np.asarray(net.bpr_nu))) @ x)


def _beckmann(net, x, caps):
    """User equilibrium minimises this (not total travel time)."""
    x = np.maximum(x, 0.0); nu = np.asarray(net.bpr_nu)
    return float(np.sum(net.free_flow_tt * (x + net.bpr_beta * x ** (nu + 1) / ((nu + 1) * caps ** nu))))


@pytest.fixture(scope='module')
def bcn():
    return load_barcelona(asset_links=[0])


@pytest.mark.parametrize('which', ['sioux_falls', 'barcelona'])
def test_equilibrium_matches_frank_wolfe(which, bcn):
    net = load_sioux_falls(n_assets=1) if which == 'sioux_falls' else bcn
    caps = net.nominal_capacities
    ab = AlgBTAP(net, rel_gap_tol=1e-6)
    xa = ab.solve(caps)
    xf = make_tap(net, backend='fast', rel_gap_tol=1e-4).solve(caps)
    assert ab.last_gap < 1e-6
    # same equilibrium: total travel time within FW's tolerance, and Algorithm B (gap 1e-6) attains a
    # Beckmann objective no worse than Frank-Wolfe stopped at gap 1e-4
    assert abs(_ttt(net, xa, caps) / _ttt(net, xf, caps) - 1.0) < 1e-3
    assert _beckmann(net, xa, caps) <= _beckmann(net, xf, caps) * (1 + 1e-9)


def test_origin_flows_conserve_demand(bcn):
    net = bcn
    ab = AlgBTAP(net, rel_gap_tol=1e-4)
    ab.solve(net.nominal_capacities)
    tails, heads = ab._tails, ab._heads
    for oi in range(0, len(ab._origins), 11):
        o = ab._origins[oi]
        bal = np.zeros(net.n_nodes)
        np.add.at(bal, heads, ab._xr[oi])
        np.subtract.at(bal, tails, ab._xr[oi])
        dem = np.zeros(net.n_nodes)
        dem[:ab._od.shape[0]] = ab._od[o]
        dem[o] = 0.0
        expected = dem.copy()
        expected[o] = -dem.sum()
        assert np.allclose(bal, expected, atol=1e-6 * max(1.0, dem.sum()))
    assert np.allclose(ab._xr.sum(axis=0), ab._x, atol=1e-6)
    assert (ab._xr >= 0).all() and (ab._x >= 0).all()


def test_warm_start_equals_cold_start_and_bushes_stay_acyclic(bcn):
    net = bcn
    rng = np.random.default_rng(1)
    cand = np.where(net.nominal_capacities < 1e8)[0]
    warm = AlgBTAP(net, rel_gap_tol=1e-6)
    warm.solve(net.nominal_capacities)
    for _ in range(3):
        caps = net.nominal_capacities.copy()
        caps[rng.choice(cand, 3, replace=False)] *= 0.05
        xw = warm.solve(caps)
        cold = AlgBTAP(net, rel_gap_tol=1e-6)
        xc = cold.solve(caps)
        assert abs(_beckmann(net, xw, caps) / _beckmann(net, xc, caps) - 1.0) < 1e-6
        assert abs(_ttt(net, xw, caps) / _ttt(net, xc, caps) - 1.0) < 1e-4
        assert warm.bushes_acyclic()
    assert warm.last_iterations < cold.last_iterations       # the warm start pays


def test_make_tap_backend_and_tolerance_switch(bcn):
    s = make_tap(bcn, backend='algb', rel_gap_tol=1e-2)
    assert isinstance(s, AlgBTAP)
    s.solve(bcn.nominal_capacities)
    assert s.last_gap < 1e-2
    s.set_rel_gap(1e-4)
    s.solve(bcn.nominal_capacities)
    assert s.last_gap < 1e-4
    with pytest.raises(ValueError):
        make_tap(bcn, backend='nope')


def test_env_step_with_algb_backend_matches_fast():
    from experiments.configs import ExperimentConfig, build_experiment
    costs = {}
    for backend in ('fast', 'algb'):
        cfg = ExperimentConfig.from_json(json.dumps({
            'network': 'sioux_falls', 'tap_backend': backend, 'seed': 42, 'run_name': f'_algb_test/{backend}',
            'instance': 'instances/instance_sf20.json', 'agent': {'agent_type': 'reactive'},
            'training': {'n_episodes': 1, 'n_eval_episodes': 1, 'eval_seed': 42}}))
        env, agent, _t = build_experiment(cfg)
        s = env.reset()
        a = np.zeros(env.config.n_assets, dtype=int)
        a[:3] = 2                                             # renovate three assets
        _s, c, _d = env.step(s, a)
        costs[backend] = (c, env.last_cost_breakdown[0])
    assert abs(costs['algb'][1] - costs['fast'][1]) <= 0.02 * max(abs(costs['fast'][1]), 1.0)
