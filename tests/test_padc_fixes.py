"""PADC fixes (2026-11-15, RL Paper notes/padc-sf-diagnosis-2026-11-15.md): the zone-cut guard on the PPO
sampler (PADC_GUARD), the travel-head symlog (PADC_TSYM) and Phase-0 behavioural cloning for the asset
critic (PADC_WS).

SF38g (TNTP Sioux Falls, all 38 roads): node 1 has exactly two roads, 1-2 (asset 0) and 1-3 (asset 1), so
renovating both at once cuts it off; either one alone does not (tests/test_zone_guard.py).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / 'tests', ROOT / 'configs'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip('torch')
from test_exp5_bcn80diag import _build, _cfg, _rand_state  # noqa: E402

SF38G = ROOT / 'instances' / 'instance_sf38g.json'
REN = 2


@pytest.fixture(autouse=True, scope='module')
def _clean():
    d = ROOT / 'results' / '_padcfix_test'
    shutil.rmtree(d, ignore_errors=True)
    yield
    shutil.rmtree(d, ignore_errors=True)


def _padc(name, actor_arch='per_asset', training_extra=None, **ppo_kwargs):
    ex = {'actor_arch': actor_arch, 'ppo_kwargs': {'critic_mode': 'asset', **ppo_kwargs}}
    c = _cfg(f'_padcfix_test/{name}', SF38G, agent_extra=ex,
             training_extra={'reward_transform': 'none', **(training_extra or {})})
    c['network'] = 'sioux_falls_tntp'
    return _build(c)


@pytest.fixture(scope='module')
def guarded():
    env, agent, _t = _padc('guard', zone_guard=True)
    return env, agent


def _state(env, d, h=None):
    from env.mdp import State
    N = env.config.n_assets
    d = np.asarray(d, float)
    h = np.zeros(N) if h is None else np.asarray(h, float)
    s = State(d, h, np.zeros(N), np.zeros(N), np.where(d >= 1, 1.0, 0.0))
    s.t = 10
    return s


# ---------------------------------------------------------------------------
# PADC_GUARD
# ---------------------------------------------------------------------------

def test_guarded_draws_never_split_and_logprobs_match(guarded):
    env, agent = guarded
    g = agent._zguard
    rng = np.random.default_rng(0)
    n_checked, blocks0 = 0, agent.zone_guard_blocks
    for _ in range(150):
        s = _rand_state(env, rng)
        closed0 = np.asarray(s.h) > 0
        if g.splits(np.flatnonzero(closed0)):
            continue                                   # already cut before the decision
        a, lp, _v, m = agent.act_with_info(s)
        assert not g.splits(np.flatnonzero(closed0 | (a == REN)))
        x = agent._state_to_tensor(s)
        lp2, _e = agent.log_probs_and_entropy(x, torch.as_tensor(a).unsqueeze(0), torch.as_tensor(m).unsqueeze(0))
        assert float(lp2[0]) == pytest.approx(lp, abs=1e-4)
        lp3, _e3 = agent._asset_log_probs(x, torch.as_tensor(a).unsqueeze(0), torch.as_tensor(m).unsqueeze(0))
        assert float(lp3.sum()) == pytest.approx(lp, abs=1e-4)
        assert np.array_equal(agent.mask_for_action(s, a), m)      # external-action path agrees
        ag = agent.act(s)
        assert not g.splits(np.flatnonzero(closed0 | (ag == REN)))
        n_checked += 1
    assert n_checked > 50
    assert agent.zone_guard_blocks > blocks0            # the guard actually bound


def test_guarded_sampler_is_the_masked_factorisation(guarded):
    """Asset 1 (d = 1.0) is visited before asset 0 (d = 0.9); 0's renovation is masked iff 1 renovates.
    So P(a0 = 2) = (1 - p1(2)) p0(2), and given a1 = 2, a0 follows p0 with action 2 removed."""
    env, agent = guarded
    N = env.config.n_assets
    d = np.zeros(N); d[1] = 1.0; d[0] = 0.9
    s = _state(env, d)
    with torch.no_grad():
        lg = agent.actor.forward(agent._state_to_tensor(s))[0]
    feas = env.feasible_actions(s)
    lg = lg.masked_fill(~torch.as_tensor(feas), -1e9)
    p0, p1 = torch.softmax(lg[0], -1).numpy(), torch.softmax(lg[1], -1).numpy()
    torch.manual_seed(1)
    draws = np.array([agent.act_with_info(s)[0][[0, 1]] for _ in range(4000)])
    n = len(draws)
    exp0 = (1.0 - p1[REN]) * p0[REN]
    se = np.sqrt(exp0 * (1 - exp0) / n)
    assert abs((draws[:, 0] == REN).mean() - exp0) < 4 * se + 1e-3
    sub = draws[draws[:, 1] == REN, 0]
    assert (sub == REN).sum() == 0
    q = p0.copy(); q[REN] = 0.0; q /= q.sum()
    for k in range(4):
        if q[k] > 0.05:
            se_k = np.sqrt(q[k] * (1 - q[k]) / len(sub))
            assert abs((sub == k).mean() - q[k]) < 4 * se_k + 1e-3


def test_mask_for_action_rejects_and_accepts(guarded):
    env, agent = guarded
    N = env.config.n_assets
    d = np.zeros(N); d[1] = 1.0; d[0] = 0.9
    s = _state(env, d)
    a = np.zeros(N, int); a[[0, 1]] = REN
    with pytest.raises(ValueError, match='zone guard'):
        agent.mask_for_action(s, a)
    # a guarded heuristic's action (ZoneCutGuard.filter, same admission order) always passes
    rng = np.random.default_rng(3)
    for _ in range(100):
        s = _rand_state(env, rng)
        if agent._zguard.splits(np.flatnonzero(np.asarray(s.h) > 0)):
            continue
        raw = np.where((rng.uniform(size=N) < 0.4) & (np.asarray(s.h) <= 0), REN, 0)
        filt = agent._zguard.filter(raw, s)
        m = agent.mask_for_action(s, filt)
        assert all(m[i, int(filt[i])] for i in range(N))


def test_guard_needs_a_factorised_actor_and_excludes_pair_mask():
    # the coordination actor is guarded since 2026-12-08 (tests/test_coord_zone_guard.py); AR is not
    with pytest.raises(ValueError, match='factorised'):
        _padc('g_ar', actor_arch='ar', zone_guard=True)
    with pytest.raises(ValueError, match='supersedes'):
        _padc('g_pair', zone_guard=True, pair_mask=True)


def test_unguarded_default_unchanged():
    _env, agent, _t = _padc('plain')
    assert agent._zguard is None and agent.travel_transform == 'none'


# ---------------------------------------------------------------------------
# PADC_TSYM
# ---------------------------------------------------------------------------

def test_travel_symlog_component():
    from agents.ppo import symlog
    env, a_sym, _t = _padc('tsym', travel_transform='symlog', travel_symlog_scale=10.0)
    _env2, a_lin, _t2 = _padc('tlin')
    sc = a_lin.comp_cost_scale
    s_ = 10.0 * sc
    rng = np.random.default_rng(7)
    st = _rand_state(env, rng)
    act = np.where(rng.uniform(size=env.config.n_assets) < 0.2, 1, 0)
    own = -a_lin.cost_components(st, act, 0.0)[:-1].sum() * sc     # own maint + risk (EUR)
    for travel in (0.01 * s_, s_, 1000.0 * s_):
        cost = own + travel
        lin, sym = a_lin.cost_components(st, act, cost), a_sym.cost_components(st, act, cost)
        assert np.allclose(lin[:-1], sym[:-1])                       # asset heads unchanged
        assert lin[-1] == pytest.approx(-travel / sc, rel=1e-9)
        assert sym[-1] == pytest.approx(-s_ * symlog(travel / s_) / sc, rel=1e-9)
    small = a_sym.cost_components(st, act, own + 0.01 * s_)[-1] / (-0.01 * s_ / sc)
    assert small == pytest.approx(1.0, rel=0.01)                     # ~linear for ordinary epochs
    big = a_sym.cost_components(st, act, own + 1000.0 * s_)[-1] / (-1000.0 * s_ / sc)
    assert big < 0.01                                                # the zone-cut tail is compressed


def test_travel_transform_needs_the_asset_critic():
    c = _cfg('_padcfix_test/tj', SF38G, agent_extra={'ppo_kwargs': {'travel_transform': 'symlog'}},
             training_extra={'reward_transform': 'none'})
    c['network'] = 'sioux_falls_tntp'
    with pytest.raises(ValueError, match="critic_mode='asset'"):
        _build(c)


# ---------------------------------------------------------------------------
# PADC_WS
# ---------------------------------------------------------------------------

def _teacher_rollout(env, agent, idx=0, n_steps=40):
    """A renovate-at-failure teacher (guard-filtered) as _collect_phase0_rollout collects it."""
    from agents.ppo import RolloutBuffer
    env.begin_episode('curriculum_phase0', idx)
    s = env.reset()
    buf = RolloutBuffer()
    for _ in range(n_steps):
        a = np.where((np.asarray(s.d) >= 0.8) & (np.asarray(s.h) <= 0), REN, 0)
        if agent._zguard is not None:
            a = agent._zguard.filter(a, s)
        m = agent.mask_for_action(s, a)
        lp, v = agent.evaluate_action(s, a, m)
        s2, cost, done = env.step(s, a)
        buf.append(state_feat=agent._state_to_tensor(s).squeeze(0).numpy(), action=a, mask=m,
                   reward=agent.training_reward(s, a, cost), log_prob=lp, value=v)
        buf.comp_rewards.append(agent.cost_components(s, a, cost))
        s = s2
        if done:
            break
    agent.finish_rollout(buf, env.config.gamma)
    return buf


@pytest.mark.parametrize('guard', [False, True])
def test_bc_asset_fits_actor_and_heads(guard):
    env, agent, _t = _padc(f'ws{int(guard)}', zone_guard=guard)
    buf = _teacher_rollout(env, agent)
    h0 = [q.detach().clone() for q in agent.asset_critic.parameters()]
    first = agent.update_bc(buf)
    assert set(first) >= {'l_bc', 'l_value', 'entropy', 'critic_ev'}
    assert all(np.isfinite(v) for v in first.values())
    for _ in range(15):
        last = agent.update_bc(buf)
    assert last['l_bc'] < first['l_bc']
    assert any(not torch.equal(a, b) for a, b in zip(h0, agent.asset_critic.parameters()))


def test_bc_asset_rejects_the_coordination_actor():
    env, agent, _t = _padc('ws_coord', actor_arch='per_asset_coord')
    from agents.ppo import RolloutBuffer
    buf = RolloutBuffer()
    buf._ret_mat = np.zeros((1, env.config.n_assets + 1), np.float32)
    with pytest.raises(NotImplementedError, match='per_asset_coord'):
        agent.update_bc(buf)
