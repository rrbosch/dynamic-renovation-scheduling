"""Zone-cut safeguard for rule-based heuristics (agents.heuristics.ZoneCutGuard, 2026-11-11).

Sioux Falls (TNTP) with all 38 roads as assets: node 1 has exactly two roads, 1-2 (asset 0) and
1-3 (asset 1), so renovating both at once cuts it off; either one alone does not.
"""
import inspect
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

import agents.heuristics as H
from agents.heuristics import ReactiveAgent, ZoneCutGuard, attach_zone_guard, zone_guard_for
from env.mdp import InfraEnv
from env.network import load_sioux_falls_tntp

ROOT = Path(__file__).resolve().parent.parent
SF38G = ROOT / 'instances' / 'instance_sf38g.json'


class _S:                                    # the two State fields the guard reads
    def __init__(self, d, h):
        self.d, self.h = np.asarray(d, float), np.asarray(h, float)


@pytest.fixture(scope='module')
def net():
    return load_sioux_falls_tntp(n_assets=38)


def test_splits(net):
    g = ZoneCutGuard(net)
    assert not g.splits([]) and not g.splits([0]) and not g.splits([1])
    assert g.splits([0, 1])                                   # node 1 cut off
    assert g.splits([0, 2])                                   # 1-2 + 2-6: node 2's only roads
    assert not g.splits([0, 5])                               # 1-2 + 4-5: every node keeps a road
    assert g.splits({0, 1, 5})                                # a superset of a cut still cuts


def test_filter_drops_cutting_start_and_keeps_order(net):
    g = ZoneCutGuard(net)
    n = net.n_assets
    a = np.zeros(n, int); a[1] = InfraEnv.ACTION_RENOVATE; a[3] = InfraEnv.ACTION_REPAIR
    h = np.zeros(n); h[0] = 3.0                               # asset 0 under renovation
    out = g.filter(a, _S(np.full(n, 0.5), h))
    assert out[1] == InfraEnv.ACTION_NONE and out[3] == InfraEnv.ACTION_REPAIR and g.deferrals == 1
    # two starts in one epoch that cut together: the more degraded one is admitted
    a = np.zeros(n, int); a[[0, 1]] = InfraEnv.ACTION_RENOVATE
    d = np.full(n, 0.5); d[1] = 1.0
    out = g.filter(a, _S(d, np.zeros(n)))
    assert out[1] == InfraEnv.ACTION_RENOVATE and out[0] == InfraEnv.ACTION_NONE and g.deferrals == 2
    # nothing to drop -> the very same array comes back
    a = np.zeros(n, int); a[5] = InfraEnv.ACTION_RENOVATE
    assert g.filter(a, _S(d, np.zeros(n))) is a


def test_every_heuristic_act_is_wrapped():
    classes = [c for _n, c in inspect.getmembers(H, inspect.isclass)
               if issubclass(c, H.HeuristicAgent) and c is not H.HeuristicAgent]
    assert len(classes) >= 9
    assert all(getattr(c.act, '_zone_guarded', False) for c in classes)


def test_unguarded_by_default_and_guarded_when_attached(net):
    from types import SimpleNamespace
    ag = ReactiveAgent(threshold=1.0, env_config=SimpleNamespace(n_assets=net.n_assets))
    s = _S(np.where(np.arange(net.n_assets) < 2, 1.0, 0.2), np.zeros(net.n_assets))
    assert ag.zone_guard is None and list(np.flatnonzero(ag.act(s) == 2)) == [0, 1]
    assert zone_guard_for(net) is None                        # no instance flag on the network
    net.heuristic_safeguard = 'zone_cut'
    try:
        attach_zone_guard(ag, net)
        assert ag.zone_guard is zone_guard_for(net)           # one guard per network
        assert list(np.flatnonzero(ag.act(s) == 2)) == [0]    # equal d -> lower index first
        ag2 = pickle.loads(pickle.dumps(ag))                  # worker round trip keeps it working
        assert list(np.flatnonzero(ag2.act(s) == 2)) == [0]
        net.heuristic_safeguard = 'bogus'
        with pytest.raises(ValueError):
            zone_guard_for(net)
    finally:
        net.heuristic_safeguard = 'none'
        net.__dict__.pop('_zone_guard', None)


def _optuna_cfg(inst_path: Path, heuristic: str = 'reactive'):
    from experiments.configs import ExperimentConfig
    return ExperimentConfig.from_json(json.dumps({
        'network': 'sioux_falls_tntp', 'tap_backend': 'null', 'seed': 42, 'instance': str(inst_path),
        'run_name': f'_pytest_zone_guard/{inst_path.stem}_{heuristic}',
        'training': {'time_budget': 1, 'early_stopping_seconds': 1, 'n_workers': 1},
        'agent': {'agent_type': 'optuna_heuristic', 'extra': {'heuristic_type': heuristic,
                                                              'n_tuning_episodes': 1}}}))


@pytest.mark.parametrize('heuristic', ['reactive', 'netconcurrency', 'valuedensity'])
def test_instance_key_reaches_every_build_path(tmp_path, heuristic):
    from experiments.configs import AgentConfig, _build_agent, build_experiment
    inst = json.loads(SF38G.read_text())
    assert inst['heuristic_safeguard'] == 'zone_cut'
    p_on = tmp_path / 'instance_on.json'; p_on.write_text(json.dumps(inst))
    inst['heuristic_safeguard'] = 'none'
    p_off = tmp_path / 'instance_off.json'; p_off.write_text(json.dumps(inst))

    env, agent, trainer = build_experiment(_optuna_cfg(p_on, heuristic))
    g = zone_guard_for(env.network)
    assert g is not None and agent.zone_guard is g
    params = {k: (v['low'] if v.get('type') != 'categorical' else v['choices'][0])
              for k, v in trainer.param_space.items()}
    assert trainer.agent_factory(params).zone_guard is g                  # every Optuna trial
    built = _build_agent(AgentConfig.from_dict({'agent_type': 'reactive', 'extra': {'threshold': 1.0}}),
                         env, 42)
    assert built.zone_guard is g                                          # PPO teachers, warm starts

    env, agent, trainer = build_experiment(_optuna_cfg(p_off, heuristic))
    assert zone_guard_for(env.network) is None and agent.zone_guard is None
    assert trainer.agent_factory(params).zone_guard is None


def test_guarded_rollout_never_cuts(net):
    """SafeReactive on SF38g over a full episode (null TAP): no post-decision closed set cuts a zone."""
    from experiments.configs import build_experiment
    env, _a, _t = build_experiment(_optuna_cfg(SF38G))
    g = zone_guard_for(env.network)
    ag = attach_zone_guard(ReactiveAgent(threshold=1.0, env_config=env.config), env.network)
    env.begin_episode('evaluation', 0, base_seed=42)
    s = env.reset()
    for _t_ in range(int(env.config.T)):
        a = ag.act(s)
        K = np.flatnonzero(np.asarray(env.post_decision_state(s, a, check=False).h) > 0)
        assert not g.splits(K.tolist())
        s, _c, _ = env.step(s, a)
    assert g.deferrals > 0                                    # the guard did bind on this instance
