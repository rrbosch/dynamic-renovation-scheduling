"""exp5-bcn80diag (2026-10-27): training-only risk shaping (RISKX), the per-asset
critic (DECOMP), the default-path guarantees of their hooks, the generator, and an
end-to-end smoke run per arm. See configs/gen_exp5_bcn80diag.py for the story."""
from __future__ import annotations

import copy
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip('torch')


@pytest.fixture
def ns_dir():
    d = ROOT / 'results' / '_exp5d_test'
    shutil.rmtree(d, ignore_errors=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope='module')
def sf_inst():
    """sf20 with a #15-style risk_rule (sf20 has none): R_i = 3 x c_ren_i."""
    src = json.loads((ROOT / 'instances' / 'instance_sf20.json').read_text())
    n = int(src['n_assets'])
    c_ren = np.asarray(src['c_ren'], float) if isinstance(src.get('c_ren'), list) else None
    if c_ren is None:
        pytest.skip('instance_sf20.json has no per-asset c_ren list')
    src['risk_rule'] = {'kind': 'test', 'renovation_cost_incl_closure': list(3.0 * c_ren)}
    p = ROOT / 'instances' / '_exp5d_test_sf20.json'
    p.write_text(json.dumps(src))
    assert len(src['risk_rule']['renovation_cost_incl_closure']) == n
    yield p
    p.unlink(missing_ok=True)


def _cfg(run_name, inst, agent_extra=None, training_extra=None):
    tr = {'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 1,
          'time_budget': 5.0, 'update_interval': 2, 'n_workers': 1, 'eval_seed': 42,
          'curriculum_phase0_episodes': 0, 'defer_eval': True, 'posthoc_eval': False}
    tr.update(training_extra or {})
    ex = {'hidden_dims': [16, 16], 'ppo_kwargs': {'mini_batch_size': 32}}
    for k, v in (agent_extra or {}).items():
        if k == 'ppo_kwargs':
            ex['ppo_kwargs'].update(v)
        else:
            ex[k] = v
    return {'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42, 'run_name': run_name,
            'instance': str(inst), 'agent': {'agent_type': 'ppo', 'extra': ex}, 'training': tr}


def _build(cfgd):
    from experiments.configs import ExperimentConfig, build_experiment
    return build_experiment(ExperimentConfig.from_json(json.dumps(cfgd)))


def _rand_state(env, rng):
    from env.mdp import State
    N = env.config.n_assets
    d = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, 1.2], N)
    h = np.where(rng.uniform(size=N) < 0.15, rng.uniform(0.1, 1.0, N), 0.0)
    s = State(d, h, (rng.uniform(size=N) < 0.1).astype(float),
              (rng.uniform(size=N) < 0.2).astype(float),
              np.where(d >= 1, rng.integers(1, 10, N), 0).astype(float))
    s.t = int(rng.integers(0, env.config.T))
    return s


# ---------------------------------------------------------------------------
# 1. default path: the new hooks reproduce today's reward and GAE exactly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('transform', ['none', 'symlog'])
def test_default_hooks_bit_identical(transform, sf_inst, ns_dir):
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _build(_cfg('_exp5d_test/def', sf_inst,
                                 training_extra={'reward_transform': transform}))
    assert agent.critic_mode == 'joint' and agent.risk_shaping is None
    rng = np.random.default_rng(3)
    for c in (0.0, 1.0, 2.5e8, 8.3e10):
        s = _rand_state(env, rng)
        assert agent.training_reward(s, np.zeros(agent.n_assets, int), c) == agent.shape_reward(c)
    buf = _collect_ppo_rollout(agent, env, 'training', 0, 42)
    ref = copy.deepcopy(buf)
    ref.compute_gae(0.0, env.config.gamma, agent.gae_lambda)
    assert np.array_equal(buf._advantages, ref._advantages)
    assert np.array_equal(buf._returns, ref._returns)
    assert buf._adv_mat is None and buf.comp_rewards == []


# ---------------------------------------------------------------------------
# 2. RISKX: shaping in the training reward only
# ---------------------------------------------------------------------------

def test_risk_shaping_training_only(sf_inst, ns_dir):
    env, agent, trainer = _build(_cfg('_exp5d_test/rx', sf_inst,
                                      training_extra={'risk_shaping': 'renovation_incl_closure'}))
    env2, agent2, trainer2 = _build(_cfg('_exp5d_test/rx_ref', sf_inst))
    R = np.asarray(json.loads(Path(sf_inst).read_text())['risk_rule']['renovation_cost_incl_closure'])
    assert np.array_equal(agent.risk_shaping, R)
    rng = np.random.default_rng(7)
    for _ in range(20):
        s = _rand_state(env, rng)
        failed = (s.d >= env.config.d_fail) & (s.h == 0)
        a = np.zeros(agent.n_assets, int)
        assert agent.training_reward(s, a, 1e6) == pytest.approx(-(1e6 + R[failed].sum()))
        assert agent2.training_reward(s, a, 1e6) == -1e6
    agent2.actor._model.load_state_dict(agent.actor._model.state_dict())
    r1 = trainer.evaluate(n_episodes=1); r2 = trainer2.evaluate(n_episodes=1)
    assert r1['mean_cost'] == pytest.approx(r2['mean_cost'])


def test_risk_shaping_rejects_unknown_rule_and_missing_instance_field(sf_inst, ns_dir):
    with pytest.raises(ValueError, match='renovation_incl_closure'):
        _build(_cfg('_exp5d_test/rx_bad', sf_inst, training_extra={'risk_shaping': 'flat'}))
    with pytest.raises(ValueError, match='risk_rule'):
        _build(_cfg('_exp5d_test/rx_none', ROOT / 'instances' / 'instance_sf20.json',
                    training_extra={'risk_shaping': 'renovation_incl_closure'}))


# ---------------------------------------------------------------------------
# 3. DECOMP: components, GAE per head, update, persistence
# ---------------------------------------------------------------------------

def _decomp(sf_inst, name='dc'):
    return _build(_cfg(f'_exp5d_test/{name}', sf_inst, agent_extra={'ppo_kwargs': {'critic_mode': 'asset'}}))


def test_components_sum_to_cost_and_match_env_split(sf_inst, ns_dir):
    env, agent, _t = _decomp(sf_inst)
    rng = np.random.default_rng(11)
    for _ in range(25):
        s = _rand_state(env, rng)
        m = env.feasible_actions(s)
        a = np.array([rng.choice(np.flatnonzero(row)) for row in m])
        env._t = s.t
        _ns, cost, _done = env.step(s, a)
        c_travel, c_maint, c_risk = env.last_cost_breakdown
        comp = agent.cost_components(s, a, cost) * agent.comp_cost_scale
        assert comp.sum() == pytest.approx(-cost, rel=1e-9, abs=1e-3)
        assert -comp[:-1].sum() == pytest.approx(c_maint + c_risk, rel=1e-9, abs=1e-3)
        assert -comp[-1] == pytest.approx(c_travel, rel=1e-9, abs=1e-3)
        assert agent.training_reward(s, a, cost) == pytest.approx(-cost / agent.comp_cost_scale)


def test_decomp_gae_per_head_matches_scalar_gae(sf_inst, ns_dir):
    from agents.ppo import RolloutBuffer
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _decomp(sf_inst)
    buf = _collect_ppo_rollout(agent, env, 'training', 0, 42)
    T, N = len(buf), agent.n_assets
    assert buf._adv_mat.shape == (T, N) and buf._ret_mat.shape == (T, N + 1)
    R = np.stack(buf.comp_rewards)
    with torch.no_grad():
        V = agent._heads_raw(torch.tensor(np.stack(buf.states).astype(np.float32))).numpy()
    head_adv = []
    for k in range(N + 1):
        ref = RolloutBuffer()
        ref.rewards = list(R[:, k]); ref.values = list(V[:, k]); ref.states = buf.states
        a_k, r_k = ref.compute_gae(0.0, env.config.gamma, agent.gae_lambda)
        head_adv.append(a_k)
        assert np.allclose(buf._ret_mat[:, k], r_k, rtol=1e-4, atol=1e-4)
    head_adv = np.stack(head_adv, axis=1)
    assert np.allclose(buf._adv_mat, head_adv[:, :N] + head_adv[:, N:], rtol=1e-4, atol=1e-4)
    assert np.allclose(buf.values, V.sum(axis=1), rtol=1e-5, atol=1e-5)


def test_decomp_update_and_save_load(sf_inst, ns_dir, tmp_path):
    from agents.ppo import RolloutBuffer
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _decomp(sf_inst)
    bufs = [_collect_ppo_rollout(agent, env, 'training', i, 42) for i in range(2)]
    merged = RolloutBuffer.merge(bufs)
    assert merged._adv_mat.shape[0] == len(merged) == sum(len(b) for b in bufs)
    w0 = [p.detach().clone() for p in agent.asset_critic.parameters()]
    a0 = [p.detach().clone() for p in agent.actor._model.parameters()]
    stats = agent.update_ppo(merged)
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(p, q) for p, q in zip(w0, agent.asset_critic.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(a0, agent.actor._model.parameters()))
    s = _rand_state(env, np.random.default_rng(0))
    v = agent.predict_value(s)
    agent.save(str(tmp_path / 'ag'))
    env2, agent2, _t2 = _decomp(sf_inst, 'dc2')
    agent2.load(str(tmp_path / 'ag'))
    assert agent2.predict_value(s) == pytest.approx(v)
    assert np.array_equal(agent2.act(s), agent.act(s))


def test_decomp_refuses_ar(sf_inst, ns_dir):
    # 2026-11-15: Phase-0 BC for the asset critic is now supported (_update_bc_asset, the PADC_WS arm);
    # tests/test_padc_fixes.py covers it. Only the AR actor stays refused.
    with pytest.raises(ValueError, match='factorised'):
        _build(_cfg('_exp5d_test/dc_ar', sf_inst,
                    agent_extra={'actor_arch': 'ar', 'ppo_kwargs': {'critic_mode': 'asset'}}))


# ---------------------------------------------------------------------------
# 4. generator
# ---------------------------------------------------------------------------

def test_generator_ten_configs_single_change_from_exp5_T():
    sys.path.insert(0, str(ROOT / 'configs'))
    import gen_exp5_bcn80diag as g
    import gen_exp5 as g5
    budget = 396000
    entries = g.build(budget)
    assert len(entries) == 10
    assert [b for _s, _c, b in entries[:5]] == ['RAW_T', 'SYMN_T', 'RISKX_T', 'DECOMP_T', 'PERASSET_T']
    inst = json.loads((ROOT / 'instances' / 'instance_bcn80_mk.json').read_text())
    for stem, cfg, arm in entries:
        seed = int(stem.rsplit('_s', 1)[1])
        base = g5.ladder_config('bcn80_mk', 'T', seed, budget)
        assert cfg['run_name'] == f'exp5_bcn80diag/bcn80_mk_{arm}_s{seed}'
        tr, btr = cfg['training'], base['training']
        diff = {k for k in set(tr) | set(btr) if tr.get(k) != btr.get(k)}
        kw = cfg['agent']['extra'].get('ppo_kwargs', {})
        if arm == 'RAW_T':
            assert diff == {'reward_transform'} and tr['reward_transform'] == 'none'
        elif arm == 'SYMN_T':
            assert diff == {'reward_cost_scale'}
            assert tr['reward_cost_scale'] == pytest.approx(np.mean(inst['c_ren']) * 80 / 20)
        elif arm == 'RISKX_T':
            assert diff == {'risk_shaping'}
        elif arm == 'DECOMP_T':
            assert diff == {'reward_transform'} and kw.get('critic_mode') == 'asset'
        else:
            assert diff == set()
            ex, bex = cfg['agent']['extra'], base['agent']['extra']
            assert ex.pop('actor_arch') == 'per_asset' and 'actor_arch' not in bex and ex == bex
        if arm not in ('DECOMP_T', 'PERASSET_T'):
            assert cfg['agent'] == base['agent']


# ---------------------------------------------------------------------------
# 5. end-to-end smoke per arm (~25 s each)
# ---------------------------------------------------------------------------

def test_per_asset_actor_ppo_update_and_save_load(sf_inst, ns_dir, tmp_path):
    from agents.fn.policy import PerAssetPolicyNetwork
    from agents.ppo import RolloutBuffer
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _build(_cfg('_exp5d_test/pa', sf_inst, agent_extra={'actor_arch': 'per_asset'}))
    assert isinstance(agent.actor, PerAssetPolicyNetwork)
    w0 = [p.detach().clone() for p in agent.actor._model.parameters()]
    stats = agent.update_ppo(RolloutBuffer.merge(
        [_collect_ppo_rollout(agent, env, 'training', i, 42) for i in range(2)]))
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(p, q) for p, q in zip(w0, agent.actor._model.parameters()))
    agent.save(str(tmp_path / 'pa'))
    env2, agent2, _t2 = _build(_cfg('_exp5d_test/pa2', sf_inst, agent_extra={'actor_arch': 'per_asset'}))
    agent2.load(str(tmp_path / 'pa'))
    rng = np.random.default_rng(2)
    for _ in range(5):
        s = _rand_state(env, rng)
        assert np.array_equal(agent2.act(s), agent.act(s))


@pytest.mark.parametrize('arm', ['RAW_T', 'SYMN_T', 'RISKX_T', 'DECOMP_T', 'PERASSET_T'])
def test_smoke_run_per_arm(arm, sf_inst, ns_dir):
    from types import SimpleNamespace
    from experiments.run import _run_one
    sys.path.insert(0, str(ROOT / 'configs'))
    import gen_exp5_bcn80diag as g
    run_dir = ns_dir / f'e2e_{arm}'
    cfgd = _cfg(f'_exp5d_test/e2e_{arm}', sf_inst, training_extra={
        'time_budget': 20.0, 'update_interval': 4, 'n_eval_episodes': 2,
        'eval_interval_seconds': 4.0, 'snapshot_interval_seconds': 8.0,
        'posthoc_eval': True, 'posthoc_eval_episodes': 2, 'snapshot_eval_episodes': 2,
        'posthoc_select_on_validation': True, 'run_probes': False, 'reward_transform': 'symlog'})
    dict(g.ARMS)[arm](cfgd, 'bcn80_mk')
    cfgp = ROOT / 'configs' / f'_exp5d_smoke_{arm}.json'
    cfgp.write_text(json.dumps(cfgd))
    try:
        _run_one(str(cfgp), SimpleNamespace(run_name=None, resume=None, workers=None), auto_resume=True)
        curve = list(csv.DictReader((run_dir / 'eval_curve.csv').open(newline='')))
        assert curve and curve[-1]['phase'] in ('final', 'agent')
        assert all(float(r['mean']) > 0 for r in curve)
        assert (run_dir / 'selected.json').exists()
        tl = list(csv.DictReader((run_dir / 'training_log.csv').open(newline='')))
        assert tl and all(np.isfinite(float(r['l_value'])) for r in tl if r['l_value'])
        if arm == 'DECOMP_T':
            assert (run_dir / 'agent' / 'ppo_asset_critic.pt').exists()
    finally:
        cfgp.unlink(missing_ok=True)
