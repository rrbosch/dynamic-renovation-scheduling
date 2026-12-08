"""Travel-baseline fix (2026-12-08): the nominal baseline is solved at the strict
BASELINE_REL_GAP whatever tolerance the TAP runs at, so a closure-free state costs ~0
travel at the training (1e-2) and evaluation (1e-3) tolerances alike. Before the fix a
TAP built at 1e-2 left a +4,057 veh-min (cold-solve) baseline error on Barcelona =
-1.4 M EUR on every step at tcf 10.
"""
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
from env.network import load_network                                   # noqa: E402
from env.tap import make_tap                                           # noqa: E402
from env.travel_model import BASELINE_REL_GAP, ExactTravel, nominal_baseline_tstt  # noqa: E402


def _bcn_env(build_tol: float):
    from experiments.configs import build_experiment, ExperimentConfig
    cfg = ExperimentConfig.from_json(json.dumps({
        'network': 'barcelona', 'tap_backend': 'algb', 'seed': 42,
        'instance': 'instances/instance_bcnmixed20g.json',
        'run_name': '_pytest_travel_baseline/reactive',
        # the TAP is BUILT at this tolerance (configs.py passes training.tap_rel_gap)
        'training': {'time_budget': 1, 'n_workers': 1, 'tap_rel_gap': build_tol},
        'agent': {'agent_type': 'reactive', 'extra': {}}}))
    env, _agent, _tr = build_experiment(cfg)
    assert env.tap_fn.rel_gap_tol == build_tol
    return env


def _nominal_state(env):
    env.begin_episode('evaluation', 0, base_seed=42)
    s = env.reset()
    assert not np.any(s.h > 0) and not np.any(s.ell > 0)   # no closure, no restriction
    return s


@pytest.mark.parametrize('build_tol', [1e-2, 1e-3])
def test_closure_free_travel_is_zero_at_any_tolerance(build_tol):
    env = _bcn_env(build_tol)
    s = _nominal_state(env)
    per_step_scale = (env.config.traffic_cost_factor * env.config.vot * env.config.dt * 365 / 60.0)
    for tol in (1e-2, 1e-3):
        env.tap_fn.set_rel_gap(tol)
        c = env.travel_cost(s)
        # within the solver noise a 1e-3 gap allows on Barcelona (~0.45 M EUR/step),
        # far below the 1.4 M EUR/step bias the loose baseline produced
        assert abs(c) < 0.5e6, (build_tol, tol, c)
        assert abs(c) / per_step_scale < 1500.0          # veh-min


def test_baseline_independent_of_build_tolerance():
    inst = json.loads((ROOT / 'instances' / 'instance_bcnmixed20g.json').read_text())
    net = load_network('barcelona', n_assets=inst['n_assets'], asset_links=inst.get('asset_links'))
    vals = []
    for tol in (1e-2, 1e-3):
        tap = make_tap(net, backend='algb', rel_gap_tol=tol)
        vals.append(nominal_baseline_tstt(net, tap))
        assert tap.rel_gap_tol == tol                    # tolerance restored after the solve
    assert abs(vals[0] - vals[1]) / vals[1] < 1e-5
    ref = make_tap(net, backend='algb', rel_gap_tol=BASELINE_REL_GAP)
    x = ref.solve(net.nominal_capacities)
    tt = net.free_flow_tt * (1 + net.bpr_beta * (x / net.nominal_capacities) ** net.bpr_nu)
    assert abs(vals[0] - float(np.sum(x * tt))) / vals[0] < 1e-5


def test_exact_travel_uses_the_same_baseline():
    env = _bcn_env(1e-2)
    et_env = ExactTravel.from_env(env)
    et_own = ExactTravel(env.network, env.tap_fn, env.config.vot, env.config.traffic_cost_factor,
                         env.config.dt, env.config.eta_ren, env.config.eta_load)
    assert abs(et_env._baseline - env._c_travel_baseline) == 0.0
    assert abs(et_own._baseline - env._c_travel_baseline) / env._c_travel_baseline < 1e-5
