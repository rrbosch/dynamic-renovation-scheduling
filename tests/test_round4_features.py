"""Round-4 machinery:

- n-step TD annotations (_assign_nstep_td) + DQNAgent td_n targets
- 'lowest_error_lazy' replay-buffer strategy
- PPOAgent save/load round trip + the 'pretrained' agent spec
- weak-b_h override (set_state_baseline_params)
"""
from __future__ import annotations

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State
from env.network import load_sioux_falls
from env.tap import make_tap
from training.buffer import Transition, ReplayBuffer
from training.trainer import _assign_nstep_td

pytest.importorskip("xgboost")

from agents.dqn import DQNAgent
from agents.fn.value_fn import XGBoostValueFn

_XGB_SMALL = {'n_estimators': 40, 'early_stopping_rounds': 5}


def _make_env(seed: int = 7, T: int = 8) -> InfraEnv:
    network = load_sioux_falls(n_assets=6)
    n = network.n_assets
    cfg = EnvConfig(
        n_assets=n, gamma=0.97, mu_h=np.full(n, 1.5), sigma_h=np.full(n, 0.3),
        delta_repair=0.1, alpha0=np.full(n, 0.05), beta=np.full(n, 6.0),
        c_ren=np.full(n, 500.0), c_rep=np.full(n, 100.0),
        asset_lengths_m=np.full(n, 200.0), T=T, d_init=None,
    )
    return InfraEnv(network, make_tap(network, backend='null'), cfg, rng_seed=seed)


def _mk_state(rng, N, t):
    s = State(rng.uniform(0, 1, N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
    s.t = t
    return s


def _episode(L, N, done_at=None, seed=3):
    """done_at: index whose transition has done=True (default: last)."""
    r = np.random.default_rng(seed)
    done_at = L - 1 if done_at is None else done_at
    sts = [_mk_state(r, N, t) for t in range(L + 1)]
    return [Transition(state=sts[t], action=np.zeros(N, dtype=int),
                       cost=float(r.uniform(50, 150)), next_state=sts[t + 1],
                       post_state=sts[t], done=(t == done_at))
            for t in range(L)]


# ---------------------------------------------------------------------------
# n-step TD annotations
# ---------------------------------------------------------------------------

def test_nstep_td_n1_equals_td0():
    gamma, L, N = 0.97, 6, 4
    trs = _episode(L, N)
    _assign_nstep_td(trs, gamma, 1)
    for t in trs:
        assert t.tdn_cost == t.cost
        if t.done:
            assert t.tdn_state is None and t.tdn_disc == 0.0
        else:
            assert t.tdn_state is t.next_state and t.tdn_disc == gamma


def test_nstep_td_n2_chain_and_terminal():
    gamma, L, N, n = 0.97, 6, 4, 2
    trs = _episode(L, N)
    _assign_nstep_td(trs, gamma, n)
    for i, t in enumerate(trs):
        if i + 2 <= L - 1:                     # full 2-step chain, no terminal hit
            assert abs(t.tdn_cost - (trs[i].cost + gamma * trs[i + 1].cost)) < 1e-12
            assert t.tdn_state is trs[i + 1].next_state
            assert abs(t.tdn_disc - gamma ** 2) < 1e-15
        else:                                  # chain hits the terminal transition
            assert t.tdn_state is None and t.tdn_disc == 0.0
    # last transition: 1-step chain ending at terminal
    assert trs[-1].tdn_cost == trs[-1].cost


def test_dqn_td_targets_n2_vs_manual():
    env = _make_env()
    N = env.config.n_assets
    gamma = env.config.gamma
    from training.trainer import TrainingConfig
    vf = XGBoostValueFn(_XGB_SMALL)
    agent = DQNAgent(vf, None, env, TrainingConfig(), td_n=2)

    trs = _episode(10, N)
    _assign_nstep_td(trs, gamma, 2)
    # fit the vf so predictions are non-trivial
    r = np.random.default_rng(0)
    fit_states = [_mk_state(r, N, t % 8) for t in range(120)]
    vf.fit_targets(fit_states, r.uniform(0, 1e4, 120))

    y = agent._td_targets(trs, vf)
    for t, yi in zip(trs, y):
        if t.tdn_state is None:
            assert abs(yi - t.tdn_cost) < 1e-9
        else:
            v = vf.predict([t.tdn_state])[0]
            assert abs(yi - (t.tdn_cost + t.tdn_disc * v)) < 1e-6

    # pre-td_n pickles (fields absent) fall back to TD(0)
    class OldTr:
        pass
    old = OldTr()
    old.cost, old.done, old.next_state = 100.0, False, trs[0].next_state
    y_old = agent._td_targets([old], vf)
    v = vf.predict([old.next_state])[0]
    assert abs(y_old[0] - (100.0 + gamma * v)) < 1e-6


def test_dqn_update_with_td_n_end_to_end():
    env = _make_env()
    N = env.config.n_assets
    from training.trainer import TrainingConfig
    agent = DQNAgent(XGBoostValueFn(_XGB_SMALL), None, env, TrainingConfig(), td_n=2)
    trs = []
    for ep in range(10):
        e = _episode(8, N, seed=ep)
        _assign_nstep_td(e, env.config.gamma, 2)
        trs.extend(e)
    agent.update(trs)
    assert agent.value_fn._fitted
    assert all(np.isfinite(t.pred_error) for t in trs)


# ---------------------------------------------------------------------------
# lowest_error_lazy buffer strategy
# ---------------------------------------------------------------------------

def test_lowest_error_lazy_evicts_lowest_batch():
    buf = ReplayBuffer(capacity=100, strategy='lowest_error_lazy',
                       knockout_fraction=0.05)
    N = 2
    r = np.random.default_rng(0)
    trs = _episode(1, N)[0]
    # fill to capacity with known errors 0..99
    stored = []
    for i in range(100):
        t = _episode(1, N, seed=i)[0]
        t.pred_error = float(i)
        buf.add(t)
        stored.append(t)
    assert len(buf) == 100
    # 4 more adds: still within the overshoot band (5% of 100 = 5)
    fresh = []
    for i in range(4):
        t = _episode(1, N, seed=100 + i)[0]     # pred_error = inf (new)
        buf.add(t)
        fresh.append(t)
    assert len(buf) == 104                       # no eviction yet (lazy)
    # 5th add triggers ONE batched eviction of the 5 lowest errors (0..4)
    t = _episode(1, N, seed=200)[0]
    buf.add(t)
    assert len(buf) == 100
    errs = [x.pred_error for x in buf._data]
    assert min(e for e in errs if np.isfinite(e)) == 5.0     # 0-4 evicted
    kept_ids = {id(x) for x in buf._data}                    # identity, not __eq__
    assert all(id(f) in kept_ids for f in fresh)             # inf never evicted


# ---------------------------------------------------------------------------
# PPO save/load + pretrained spec + weak b_h
# ---------------------------------------------------------------------------

def test_ppo_save_load_roundtrip(tmp_path):
    pytest.importorskip("torch")
    from agents.ppo import PPOAgent
    env = _make_env()
    N = env.config.n_assets
    kw = dict(env=env, input_dim=5 * N + 1, n_assets=N, hidden_dims=[16, 16],
              finite_horizon=True)
    a1 = PPOAgent(**kw)
    a1.save(str(tmp_path))
    a2 = PPOAgent(**kw)
    a2.load(str(tmp_path))
    env.begin_episode("default", 0)
    s = env.reset()
    np.testing.assert_array_equal(a1.act(s), a2.act(s))


def test_pretrained_spec_builds_and_loads(tmp_path):
    pytest.importorskip("torch")
    import json
    from agents.ppo import PPOAgent
    from experiments.configs import AgentConfig, _build_agent
    env = _make_env()
    N = env.config.n_assets
    src = PPOAgent(env=env, input_dim=5 * N + 1, n_assets=N,
                   hidden_dims=[64, 64], finite_horizon=True)
    src.save(str(tmp_path / 'agent'))
    # a minimal source config whose agent block matches src's architecture
    cfg_p = tmp_path / 'src_config.json'
    cfg_p.write_text(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 0,
        'run_name': 'x', 'instance': 'x', 'training': {},
        'agent': {'agent_type': 'ppo', 'extra': {'hidden_dims': [64, 64]}},
    }))
    ag = _build_agent(AgentConfig(
        agent_type='pretrained',
        extra={'config': str(cfg_p), 'load_path': str(tmp_path / 'agent')},
    ), env, seed=0)
    assert isinstance(ag, PPOAgent)
    env.begin_episode("default", 0)
    s = env.reset()
    np.testing.assert_array_equal(ag.act(s), src.act(s))


def test_weak_state_baseline_params():
    vf = XGBoostValueFn(_XGB_SMALL)
    vf.set_state_baseline_params({'max_depth': 3, 'n_estimators': 50})
    r = np.random.default_rng(1)
    X = r.uniform(0, 1, (200, 10))
    y = r.uniform(0, 1e6, 200)
    vf._fit_state_baseline(X, y)
    booster = vf._state_baseline
    assert booster.get_params()['max_depth'] == 3
    assert booster.get_params()['n_estimators'] == 50
    # frozen: second call must not refit
    m = vf._state_baseline
    vf._fit_state_baseline(X, y * 2)
    assert vf._state_baseline is m
