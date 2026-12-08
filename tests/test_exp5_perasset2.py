"""exp5-perasset blocks 2 and 3 (2026-11-03): per-asset actor identity encodings (one-hot, static +
embedding), the coordination actor (PADC_CO), the RISKX penalty scale, and the generator's block 2.
See configs/gen_exp5_perasset.py."""
from __future__ import annotations

import json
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


@pytest.fixture()
def ns_dir():
    d = ROOT / 'results' / '_exp5p2_test'
    shutil.rmtree(d, ignore_errors=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope='module')
def cc_inst():
    """sf20 with a #15-style risk_rule incl. single-closure travel costs (sf20 has none)."""
    src = json.loads((ROOT / 'instances' / 'instance_sf20.json').read_text())
    n = int(src['n_assets'])
    if not isinstance(src.get('c_ren'), list):
        pytest.skip('instance_sf20.json has no per-asset c_ren list')
    c_ren = np.asarray(src['c_ren'], float)
    cc = np.linspace(0.05, 0.9, n) * c_ren
    src['risk_rule'] = {'kind': 'test', 'renovation_cost_incl_closure': list(3.0 * c_ren),
                        'single_closure_cost_per_epoch': list(cc)}
    p = ROOT / 'instances' / '_exp5p2_test_sf20.json'
    p.write_text(json.dumps(src))
    yield p
    p.unlink(missing_ok=True)


def _padc(inst, name, **extra):
    ex = {'actor_arch': 'per_asset', 'ppo_kwargs': {'critic_mode': 'asset'}}
    ex.update(extra)
    return _build(_cfg(f'_exp5p2_test/{name}', inst, agent_extra=ex,
                       training_extra={'reward_transform': 'none'}))


def _train_save_load(inst, name, tmp_path, **extra):
    from agents.ppo import RolloutBuffer
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _padc(inst, name, **extra)
    merged = RolloutBuffer.merge([_collect_ppo_rollout(agent, env, 'training', i, 42) for i in range(2)])
    p0 = [q.detach().clone() for q in agent.actor._model.parameters()]
    stats = agent.update_ppo(merged)
    assert all(np.isfinite(v) for v in stats.values())
    changed = [not torch.equal(a, b) for a, b in zip(p0, agent.actor._model.parameters())]
    agent.save(str(tmp_path / name))
    _env2, agent2, _t2 = _padc(inst, name + '2', **extra)
    agent2.load(str(tmp_path / name))
    rng = np.random.default_rng(5)
    for _ in range(5):
        s = _rand_state(env, rng)
        assert np.array_equal(agent2.act(s), agent.act(s))
    return env, agent, merged, changed


# ---------------------------------------------------------------------------
# 1. actor identity encodings
# ---------------------------------------------------------------------------

def test_env_config_carries_the_closure_cost(cc_inst):
    env, _agent, _t = _padc(cc_inst, 'cc')
    rr = json.loads(Path(cc_inst).read_text())['risk_rule']
    assert np.allclose(env.config.single_closure_cost, rr['single_closure_cost_per_epoch'])


@pytest.mark.parametrize('asset_id', ['onehot', 'static'])
def test_identity_encodings_train_and_reload(asset_id, cc_inst, ns_dir, tmp_path):
    env, agent, _m, changed = _train_save_load(cc_inst, f'id_{asset_id}', tmp_path,
                                               actor_asset_id=asset_id)
    N = env.config.n_assets
    assert agent.actor.asset_id == asset_id
    assert agent.actor.obs_dim == (9 + N if asset_id == 'onehot' else 9 + 5 + 8)
    assert any(changed)
    if asset_id == 'static':
        cc = np.asarray(env.config.single_closure_cost)
        st = agent.actor._static.numpy()
        assert np.allclose(st[:, -1], cc / cc.mean(), rtol=1e-5)
        assert np.allclose(st.mean(axis=0)[st.mean(axis=0) > 0], 1.0, rtol=1e-5)


def test_index_identity_is_the_old_actor(cc_inst):
    import torch.nn as nn
    _env, agent, _t = _padc(cc_inst, 'idx')
    assert isinstance(agent.actor._model, nn.Sequential) and agent.actor.obs_dim == 9


def test_asset_id_needs_the_per_asset_actor(cc_inst):
    with pytest.raises(ValueError, match='actor_asset_id'):
        _build(_cfg('_exp5p2_test/bad', cc_inst, agent_extra={'actor_asset_id': 'onehot'}))


# ---------------------------------------------------------------------------
# 2. coordination actor (PADC_CO)
# ---------------------------------------------------------------------------

def test_coord_actor_codes_logprobs_update_reload(cc_inst, ns_dir, tmp_path):
    from agents.fn.policy import PerAssetCoordPolicyNetwork
    env, agent, merged, changed = _train_save_load(cc_inst, 'co', tmp_path,
                                                   actor_arch='per_asset_coord')
    assert isinstance(agent.actor, PerAssetCoordPolicyNetwork)
    A = np.stack(merged.actions)
    M = np.stack(merged.masks)
    assert A.min() >= 0 and A.max() <= 7
    a0, keep = A % 4, A // 4
    gated = np.isin(a0, (2, 3)) & M[..., 0]
    assert (keep[~gated] == 1).all()                       # no gate -> keep by convention
    ex = agent.executed_action(A)
    assert (ex == np.where(keep == 1, a0, 0)).all()
    assert np.take_along_axis(M, a0[..., None], -1).all()  # proposals drawn under the mask
    assert np.take_along_axis(M, ex[..., None], -1).all()  # deferral to 'none' is feasible
    assert any(changed)
    # the coordination net is part of the trained / saved actor
    names = {k.split('.')[0] for k in agent.actor._model.state_dict()}
    assert names == {'prop', 'coord', 'emb'}


def test_coord_logprob_matches_collection(cc_inst, ns_dir):
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _padc(cc_inst, 'co_lp', actor_arch='per_asset_coord')
    buf = _collect_ppo_rollout(agent, env, 'training', 0, 42)
    S = torch.tensor(np.stack(buf.states))
    A = torch.tensor(np.stack(buf.actions), dtype=torch.long)
    M = torch.tensor(np.stack(buf.masks))
    with torch.no_grad():
        lp, ent = agent._asset_log_probs(S, A, M)
    assert np.allclose(lp.sum(-1).numpy(), np.array(buf.old_log_probs), atol=1e-4)
    assert (ent >= -1e-6).all()


def test_coord_gate_starts_mostly_open(cc_inst):
    _env, agent, _t = _padc(cc_inst, 'co_bias', actor_arch='per_asset_coord')
    x = torch.zeros(3, agent.input_dim)
    a0 = torch.full((3, agent.n_assets), 2, dtype=torch.long)
    p_keep = torch.softmax(agent.actor.gate_logits(x, a0), dim=-1)[..., 1]
    assert 0.8 < float(p_keep.mean().detach()) < 0.97


def _coord_joint(inst, name):
    """PERASSET_CO_T (bcnmg-ablation, 2026-11-16): the gate with the joint critic and the symlog reward."""
    return _build(_cfg(f'_exp5p2_test/{name}', inst, agent_extra={'actor_arch': 'per_asset_coord'},
                       training_extra={'reward_transform': 'symlog'}))


def test_coord_with_the_joint_critic_trains_and_reloads(cc_inst, ns_dir, tmp_path):
    """The gate no longer needs the asset critic: codes are collected, scored consistently by the joint
    PPO update, the actor (prop + coord + emb) moves, and save / load reproduces the greedy policy."""
    from agents.fn.policy import PerAssetCoordPolicyNetwork
    from agents.ppo import RolloutBuffer
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _coord_joint(cc_inst, 'coj')
    assert isinstance(agent.actor, PerAssetCoordPolicyNetwork) and agent.critic_mode == 'joint'
    assert agent.reward_transform == 'symlog'
    merged = RolloutBuffer.merge([_collect_ppo_rollout(agent, env, 'training', i, 42) for i in range(2)])
    A = np.stack(merged.actions)
    assert A.min() >= 0 and A.max() <= 7
    S = torch.tensor(np.stack(merged.states))
    At = torch.tensor(A, dtype=torch.long)
    M = torch.tensor(np.stack(merged.masks))
    with torch.no_grad():
        lp, _ent = agent._asset_log_probs(S, At, M)
    assert np.allclose(lp.sum(-1).numpy(), np.array(merged.old_log_probs), atol=1e-4)
    p0 = {k: v.detach().clone() for k, v in agent.actor._model.state_dict().items()}
    stats = agent.update_ppo(merged)
    assert all(np.isfinite(v) for v in stats.values())
    moved = {k.split('.')[0] for k, v in agent.actor._model.state_dict().items() if not torch.equal(v, p0[k])}
    assert {'prop', 'coord'} <= moved
    agent.save(str(tmp_path / 'coj'))
    _e2, agent2, _t2 = _coord_joint(cc_inst, 'coj2')
    agent2.load(str(tmp_path / 'coj'))
    rng = np.random.default_rng(5)
    for _ in range(5):
        st = _rand_state(env, rng)
        assert np.array_equal(agent2.act(st), agent.act(st))


# ---------------------------------------------------------------------------
# 3. RISKX penalty scale
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('scale', [None, 10.0])
def test_risk_shaping_scale(scale, cc_inst):
    tr = {'risk_shaping': 'renovation_incl_closure'}
    if scale is not None:
        tr['risk_shaping_scale'] = scale
    _env, agent, _t = _build(_cfg('_exp5p2_test/rx', cc_inst, training_extra=tr))
    R = np.asarray(json.loads(Path(cc_inst).read_text())['risk_rule']['renovation_cost_incl_closure'])
    assert np.allclose(agent.risk_shaping, (scale or 1.0) * R)


# ---------------------------------------------------------------------------
# 4. generator block 2
# ---------------------------------------------------------------------------

def test_generator_block2():
    import gen_exp5 as g5
    import gen_exp5_perasset as g
    budget = 396000
    entries = g.build(budget)
    assert len(entries) == 41
    block2 = entries[16:33]
    assert [b for _s, _c, b in block2[:-1]] == [a for a, _f in g.ARMS2] * 4
    assert block2[-1][0] == 'exp5p_bcn80_mk_RISKX10_T_s42'
    for stem, cfg, arm in block2:
        inst = '_'.join(cfg['run_name'].split('/')[1].split('_')[:2])
        seed = int(stem.rsplit('_s', 1)[1])
        base = g5.ladder_config(inst, g.BASE2.get(arm, 'T'), seed, budget)
        tr, btr = cfg['training'], base['training']
        diff = {k for k in set(tr) | set(btr) if tr.get(k) != btr.get(k)}
        ex = dict(cfg['agent']['extra']); bex = dict(base['agent']['extra'])
        kw = dict(ex.pop('ppo_kwargs', {})); bkw = dict(bex.pop('ppo_kwargs', {}))
        snap = set(g.SNAPSHOT)
        if arm == 'RISKX10_T':
            assert diff == snap | {'risk_shaping', 'risk_shaping_scale'}
            assert tr['risk_shaping_scale'] == 10.0 and tr['reward_transform'] == 'symlog'
            assert ex == bex and kw == bkw
            continue
        assert inst in g.INSTANCES2
        assert diff == snap | {'reward_transform'} and tr['reward_transform'] == 'none'
        assert kw.pop('critic_mode') == 'asset' and kw == bkw
        arch = ex.pop('actor_arch')
        aid = ex.pop('actor_asset_id', 'index')
        assert ex == bex
        assert (arch, aid) == {'PADC_OH_T': ('per_asset', 'onehot'),
                               'PADC_SE_T': ('per_asset', 'static'),
                               'PADC_CO_T': ('per_asset_coord', 'index'),
                               'PADC_TS_T': ('per_asset', 'index')}[arm]
        if arm == 'PADC_TS_T':
            assert tr['curriculum_ts_only'] is True and tr['travel_surrogate']['enabled']


# ---------------------------------------------------------------------------
# 5. block 3: the controls (actor-only width, per-asset actor on linear reward)
# ---------------------------------------------------------------------------

def test_actor_hidden_dims_widens_the_actor_only(cc_inst):
    import torch.nn as nn
    _env, agent, _t = _build(_cfg('_exp5p2_test/wide', cc_inst,
                                  agent_extra={'actor_hidden_dims': [48, 48]}))
    a = [m.out_features for m in agent.actor._model if isinstance(m, nn.Linear)]
    c = [m.out_features for m in agent.critic._model if isinstance(m, nn.Linear)]
    assert a[:2] == [48, 48] and c[:2] == [16, 16]            # _cfg's hidden_dims = [16, 16]
    _env2, agent2, _t2 = _build(_cfg('_exp5p2_test/narrow', cc_inst))
    a2 = [m.out_features for m in agent2.actor._model if isinstance(m, nn.Linear)]
    assert a2[:2] == [16, 16]                                  # default: actor = hidden_dims


def test_generator_block3():
    import gen_exp5 as g5
    import gen_exp5_perasset as g
    budget = 396000
    entries = g.build(budget)
    block3 = entries[33:]
    assert [b for _s, _c, b in block3] == [a for a, _f in g.ARMS3] * 4
    assert [int(s.rsplit('_s', 1)[1]) for s, _c, _b in block3] == [42] * 4 + [43] * 4
    for stem, cfg, arm in block3:
        inst = '_'.join(cfg['run_name'].split('/')[1].split('_')[:2])
        seed = int(stem.rsplit('_s', 1)[1])
        assert inst in g.INSTANCES2
        base = g5.ladder_config(inst, 'T', seed, budget)
        tr, btr = cfg['training'], base['training']
        diff = {k for k in set(tr) | set(btr) if tr.get(k) != btr.get(k)}
        ex, bex = dict(cfg['agent']['extra']), dict(base['agent']['extra'])
        assert ex.pop('ppo_kwargs', {}) == bex.pop('ppo_kwargs', {})   # joint critic in both
        snap = set(g.SNAPSHOT)
        if arm == 'PERASSET_RAW_T':
            assert diff == snap | {'reward_transform'} and tr['reward_transform'] == 'none'
            assert ex.pop('actor_arch') == 'per_asset' and ex == bex
        else:
            assert diff == snap and tr['reward_transform'] == 'symlog'
            assert ex.pop('actor_hidden_dims') == [256, 256] and ex == bex
            assert bex['hidden_dims'] == [64, 64] and 'actor_arch' not in ex
