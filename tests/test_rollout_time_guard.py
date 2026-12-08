"""R5 search time guard + in-rollout zone guard (agents/rollout.py, Robbert 2026-12-08).

Time guard: per decision epoch b = safety x B / (ceil(episodes / workers) x eval_length); decision t may run
until episode_start + b (t + 1) (fast epochs bank time, no borrowing). Past the deadline the search stops and
unevaluated assets keep the base policy's action. Zone guard: the base policy's renovation starts inside the
simulated rollouts are deferred when they split the zones; the root search stays unguarded.
Sioux Falls (TNTP, all 38 roads, null TAP): assets 0 and 1 are node 1's only roads.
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

import agents.rollout as R                                               # noqa: E402
from agents.base import Agent                                            # noqa: E402
from env.mdp import InfraEnv                                             # noqa: E402

SF38G = ROOT / 'instances' / 'instance_sf38g.json'


@pytest.fixture(scope='module')
def env():
    from experiments.configs import ExperimentConfig, build_experiment
    cfg = ExperimentConfig.from_json(json.dumps({
        'network': 'sioux_falls_tntp', 'tap_backend': 'null', 'seed': 42, 'instance': str(SF38G),
        'run_name': '_pytest_rollout_guard/sf38g', 'training': {'time_budget': 1, 'n_workers': 1},
        'agent': {'agent_type': 'reactive', 'extra': {}}}))
    e, _a, _t = build_experiment(cfg)
    return e


class _Fixed(Agent):
    """Base policy returning a fixed action vector (masked to feasibility by the wrapper)."""
    def __init__(self, a):
        self.a = np.asarray(a, dtype=int)

    def act(self, state):
        return self.a.copy()


def _state(env, d):
    env.begin_episode('evaluation', 0, 42)
    s = env.reset()
    s.d = np.asarray(d, float).copy()
    return s


def _agent(env, base, **kw):
    return R.SequentialMCRolloutAgent(rollout_policy=base, env=env, rollout_horizon=3, seed=0,
                                      selection='adaptive', min_rollouts=4, max_rollouts=8,
                                      rollout_batch=2, **kw)


def test_step_budget_formula(env):
    ag = _agent(env, _Fixed(np.zeros(38)), time_budget_seconds=3600.0, time_budget_workers=16,
                time_budget_episodes=50, time_budget_safety=1.0)
    assert ag.step_budget_seconds(100) == pytest.approx(3600.0 / (4 * 100))   # 4 waves of 16
    ag2 = _agent(env, _Fixed(np.zeros(38)), time_budget_seconds=3600.0, time_budget_workers=64,
                 time_budget_episodes=50, time_budget_safety=0.9)
    assert ag2.step_budget_seconds(100) == pytest.approx(0.9 * 36.0)            # one wave
    assert _agent(env, _Fixed(np.zeros(38))).step_budget_seconds(100) is None   # off by default


def test_off_by_default_logs_nothing(env):
    s = _state(env, np.full(38, 0.9))
    ag = _agent(env, _Fixed(np.zeros(38)))
    ag.act(s)
    assert 'search_truncated' not in ag.step_metrics


def test_cumulative_deadline_banks_time(env, monkeypatch):
    clock = {'t': 1000.0}
    monkeypatch.setattr(R.time, 'monotonic', lambda: clock['t'])
    ag = _agent(env, _Fixed(np.zeros(38)), time_budget_seconds=200.0, time_budget_workers=1,
                time_budget_episodes=1, time_budget_safety=1.0)
    ag.on_episode_start('evaluation', 0, 42, env, 20)      # b = 200 / 20 = 10 s
    s = _state(env, np.zeros(38))
    for t, expect in ((0, 1010.0), (3, 1040.0)):
        s.t = t
        ag._arm_deadline(s)
        assert ag._deadline == pytest.approx(expect)
    clock['t'] = 1035.0                                     # epochs 0-2 took 35 s of their 30 s...
    s.t = 3
    ag._arm_deadline(s)
    assert not ag._out_of_time()                            # ...epoch 3 still has 5 s (no borrowing)
    clock['t'] = 1040.0
    assert ag._out_of_time() and ag._truncated


def test_exhausted_budget_returns_the_base_action(env):
    base = np.zeros(38, dtype=int)
    base[[3, 7]] = InfraEnv.ACTION_RENOVATE
    s = _state(env, np.full(38, 0.95))
    ag = _agent(env, _Fixed(base), time_budget_seconds=1e-9, time_budget_workers=1,
                time_budget_episodes=1)
    ag.on_episode_start('evaluation', 0, 42, env, 10)
    a = ag.act(s)
    feas = env.feasible_actions(s)
    expect = np.where(feas[np.arange(38), base], base, 0)
    assert np.array_equal(a, expect)
    assert ag.step_metrics['search_truncated'] is True
    assert ag.step_metrics['n_rollout_sims'] == 0


def test_ample_budget_matches_the_unguarded_search(env):
    s = _state(env, np.linspace(0.5, 1.0, 38))
    base = np.zeros(38, dtype=int)
    a0 = _agent(env, _Fixed(base)).act(s)
    ag = _agent(env, _Fixed(base), time_budget_seconds=1e9, time_budget_workers=1, time_budget_episodes=1)
    ag.on_episode_start('evaluation', 0, 42, env, 10)
    a1 = ag.act(s)
    assert np.array_equal(a0, a1) and ag.step_metrics['search_truncated'] is False


def test_time_guard_needs_adaptive(env):
    with pytest.raises(ValueError):
        R.SequentialMCRolloutAgent(rollout_policy=_Fixed(np.zeros(38)), env=env, selection='fixed',
                                   time_budget_seconds=10.0)


def _rollout_actions(env, guard: bool):
    """Actions the env sees inside one simulated rollout of a base that renovates assets 0 and 1."""
    base = np.zeros(38, dtype=int)
    base[[0, 1]] = InfraEnv.ACTION_RENOVATE                  # together they cut node 1 off
    ag = _agent(env, _Fixed(base), rollout_zone_guard=guard)
    seen = []
    orig = env.post_decision_state

    def spy(state, action, *a, **k):
        seen.append(np.asarray(action).copy())
        return orig(state, action, *a, **k)
    env.post_decision_state = spy
    try:
        s = _state(env, np.full(38, 0.9))
        ag._single_rollout(s, 1, 2, s, 0)
    finally:
        env.post_decision_state = orig
    return seen


def test_zone_guard_inside_rollouts_only(env):
    unguarded = _rollout_actions(env, guard=False)
    guarded = _rollout_actions(env, guard=True)
    both = lambda acts: any(a[0] == 2 and a[1] == 2 for a in acts)
    assert both(unguarded)                                   # the base cuts node 1 off
    assert not both(guarded)                                 # the guard defers one of the two
    assert any(a[0] == 2 or a[1] == 2 for a in guarded)      # the other start still goes ahead
    # the root search is not guarded: a root candidate renovating both is still feasible
    ag = _agent(env, _Fixed(np.zeros(38)), rollout_zone_guard=True)
    s = _state(env, np.full(38, 0.9))
    cand = np.zeros(38, dtype=int)
    cand[[0, 1]] = 2
    ag._sim_count = 0                                        # set by act(); called directly here
    q = ag._q_samples(s, cand, 2, {})
    assert q.shape == (2,)
