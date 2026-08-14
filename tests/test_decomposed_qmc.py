"""Round-3 value-representation features:

- DecomposedValueFn (V' = V'_mr + V'_tv, component targets from the trainer's
  backward pass, ADPAgent routing)
- QMCAgent (MC fitted-Q on state-action pairs; Q-scored steepest-descent
  search with NO env cost calls)
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from env.mdp import InfraEnv, EnvConfig, State
from env.network import load_sioux_falls
from env.tap import make_tap
from training.buffer import Transition
from training.trainer import _assign_mc_returns

pytest.importorskip("xgboost")

from agents.dqn import ADPAgent, QMCAgent
from agents.fn.value_fn import DecomposedValueFn, XGBoostValueFn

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


def _states(n_states, N, T, seed=0):
    r = np.random.default_rng(seed)
    out = []
    for k in range(n_states):
        s = State(r.uniform(0, 1, N), np.zeros(N), np.zeros(N),
                  np.zeros(N), np.zeros(N))
        s.t = int(k % T)
        out.append(s)
    return out


def _episode_transitions(L, N, gamma, seed=3):
    r = np.random.default_rng(seed)
    trs = []
    sts = _states(L + 1, N, T=L + 1, seed=seed)
    for t in range(L):
        trs.append(Transition(
            state=sts[t], action=np.zeros(N, dtype=int), cost=float(r.uniform(50, 150)),
            next_state=sts[t + 1], post_state=sts[t], done=(t == L - 1),
            cost_travel=float(r.uniform(5, 25))))
    return trs


class _StubAgent:
    def __init__(self, vf, n_step=0):
        self.value_fn = vf
        self.n_step = n_step


# ---------------------------------------------------------------------------
# DecomposedValueFn
# ---------------------------------------------------------------------------

def test_decomposed_fit_predict_saveload(tmp_path):
    vf = DecomposedValueFn(xgb_params=_XGB_SMALL)
    vf.set_baseline_enabled(True)
    vf.set_target_transform('symlog')
    states = _states(200, N=4, T=40)
    r = np.random.default_rng(1)
    vf.fit_components(states, r.uniform(0, 1e9, 200), r.uniform(0, 5e9, 200))
    assert {'mr_prmse', 'mr_rank_error', 'tv_prmse', 'tv_rank_error'} <= set(vf.last_fit_metrics)

    v_mr, v_tv = vf.predict_components(states[:10])
    np.testing.assert_allclose(vf.predict(states[:10]), v_mr + v_tv)

    p = str(tmp_path / 'vfn')
    vf.save(p)
    vf2 = DecomposedValueFn()
    vf2.load(p)
    np.testing.assert_allclose(vf2.predict(states[:10]), v_mr + v_tv)


def test_decomposed_rejects_heuristic_state_and_direct_fit():
    vf = DecomposedValueFn()
    with pytest.raises(ValueError):
        vf.set_baseline_mode('heuristic_state')
    with pytest.raises(RuntimeError):
        vf.fit_targets([], np.zeros(0))
    with pytest.raises(RuntimeError):
        vf.fit(np.zeros((1, 1)), np.zeros(1))


def test_component_mc_returns_full_horizon():
    gamma, L, N = 0.97, 12, 4
    trs = _episode_transitions(L, N, gamma)
    _assign_mc_returns(trs, gamma, 'none', _StubAgent(DecomposedValueFn()))
    G = G_tv = 0.0
    for i in range(L - 1, -1, -1):
        G = trs[i].cost + gamma * G
        G_tv = trs[i].cost_travel + gamma * G_tv
        assert abs(trs[i].mc_return - G) < 1e-9
        assert abs(trs[i].mc_return_travel - G_tv) < 1e-9


def test_component_mc_returns_nstep_bootstraps_per_head():
    gamma, L, N, n = 0.97, 12, 4, 3
    vf = DecomposedValueFn(xgb_params=_XGB_SMALL)
    fit_states = _states(150, N, T=L + 1, seed=9)
    r = np.random.default_rng(2)
    vf.fit_components(fit_states, r.uniform(0, 1e3, 150), r.uniform(0, 5e3, 150))

    trs = _episode_transitions(L, N, gamma)
    _assign_mc_returns(trs, gamma, 'none', _StubAgent(vf, n_step=n))
    vp_mr, vp_tv = vf.predict_components([t.post_state for t in trs])
    for i in range(L - n):
        exp_tv = (gamma ** n) * vp_tv[i + n] + sum(
            (gamma ** k) * trs[i + k].cost_travel for k in range(n + 1))
        exp_tot = (gamma ** n) * (vp_mr[i + n] + vp_tv[i + n]) + sum(
            (gamma ** k) * trs[i + k].cost for k in range(n + 1))
        assert abs(trs[i].mc_return_travel - exp_tv) < 1e-6
        assert abs(trs[i].mc_return - exp_tot) < 1e-6


def test_nondecomposed_backward_pass_bit_identical():
    """The travel bookkeeping must not perturb mc_return for ordinary agents."""
    gamma, L, N = 0.97, 10, 4
    trs = _episode_transitions(L, N, gamma)
    _assign_mc_returns(trs, gamma, 'none', _StubAgent(XGBoostValueFn(_XGB_SMALL)))
    G = 0.0
    for i in range(L - 1, -1, -1):
        G = trs[i].cost + gamma * G
        assert trs[i].mc_return == G                       # exact same float ops


def test_adp_update_routes_component_targets():
    env = _make_env()
    N = env.config.n_assets
    from training.trainer import TrainingConfig
    vf = DecomposedValueFn(xgb_params=_XGB_SMALL)
    agent = ADPAgent(vf, None, env, TrainingConfig())
    trs = []
    for ep in range(12):
        e = _episode_transitions(10, N, env.config.gamma, seed=ep)
        _assign_mc_returns(e, env.config.gamma, 'none', agent)
        trs.extend(e)
    agent.update(trs)
    assert vf.mr._fitted and vf.tv._fitted
    assert all(np.isfinite(t.pred_error) for t in trs)     # errors from summed predict


# ---------------------------------------------------------------------------
# QMCAgent
# ---------------------------------------------------------------------------

def test_qmc_action_onehot_layout():
    a = np.array([[0, 3, 1], [2, 0, 0]])
    oh = QMCAgent._action_onehot(a)
    assert oh.shape == (2, 12)
    expect0 = np.zeros(12)
    expect0[[0, 4 + 3, 8 + 1]] = 1
    expect1 = np.zeros(12)
    expect1[[2, 4, 8]] = 1
    np.testing.assert_array_equal(oh[0], expect0)
    np.testing.assert_array_equal(oh[1], expect1)


def _fitted_qmc(env, **kw):
    agent = QMCAgent(env=env, xgb_params=_XGB_SMALL, **kw)
    env.begin_episode("default", 0)
    s = env.reset()
    trs = []
    r = np.random.default_rng(0)
    for t in range(30):
        feas = env.feasible_actions(s)
        a = np.array([r.choice(np.flatnonzero(feas[i])) for i in range(env.config.n_assets)])
        ns, c, done = env.step(s, a)
        trs.append(Transition(state=s.copy(), action=a, cost=c, next_state=ns.copy(),
                              post_state=env.post_decision_state(s, a).copy(), done=done,
                              cost_travel=env.last_cost_breakdown[0]))
        s = ns
    _assign_mc_returns(trs, env.config.gamma, 'none', agent)
    agent.update(trs)
    return agent, trs


def test_qmc_update_act_and_roundtrip(tmp_path):
    env = _make_env()
    agent, trs = _fitted_qmc(env)
    assert agent._fitted
    assert {'prmse', 'rank_error'} <= set(agent.last_fit_metrics)
    assert agent.value_fn is agent and agent.prefers_full_dataset
    assert all(np.isfinite(t.pred_error) for t in trs)

    a = agent.act(trs[0].state)
    feas = env.feasible_actions(trs[0].state)
    assert all(feas[i, a[i]] for i in range(len(a)))       # search stays feasible
    np.testing.assert_array_equal(agent.act(trs[0].state), a)   # deterministic

    agent.save(str(tmp_path))
    agent2 = QMCAgent(env=env, xgb_params=_XGB_SMALL)
    agent2.load(str(tmp_path))
    np.testing.assert_array_equal(agent2.act(trs[0].state), a)

    agent3 = pickle.loads(pickle.dumps(agent))             # spawn-worker requirement
    np.testing.assert_array_equal(agent3.act(trs[0].state), a)


def test_qmc_search_makes_no_env_cost_calls():
    env = _make_env()
    agent, trs = _fitted_qmc(env)

    def _boom(*a, **k):
        raise AssertionError("QMC search must not call env cost functions")

    env.travel_cost = _boom
    env.immediate_cost = _boom
    env.immediate_cost_components = _boom
    agent.act(trs[0].state)                                # must not raise


def test_qmc_symlog_and_bootstrap_rejection():
    env = _make_env()
    agent, trs = _fitted_qmc(env, target_transform='symlog')
    assert agent._fitted
    a = agent.act(trs[0].state)
    feas = env.feasible_actions(trs[0].state)
    assert all(feas[i, a[i]] for i in range(len(a)))
    with pytest.raises(NotImplementedError):
        agent.predict([trs[0].state])                      # bootstrap unsupported
    with pytest.raises(ValueError):
        QMCAgent(env=env, target_transform='bogus')
