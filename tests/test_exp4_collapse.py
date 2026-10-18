"""exp4-collapse (2026-10-07): zone-splitting pairs, the four diagnostic PPO
arms (MASK / AR / POPART / SYMLOG), the pair_hits metric, the generator and the
process_results fixes. See configs/gen_exp4_collapse.py for the story."""
from __future__ import annotations

import csv
import io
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

ANA = {n: ROOT / 'instances' / f'instance_exp3_{n}.json' for n in ('ana20', 'ana40', 'ana80')}


def _ana_env(name):
    if not ANA[name].exists():
        pytest.skip(f'{ANA[name].name} missing')
    from experiments.apply_risk_rule import build_env
    env, _inst = build_env(ANA[name], tap_backend='null')
    return env


def _sf_cfg(run_name, agent_extra=None, training_extra=None):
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
            'instance': 'instances/instance_sf20.json',
            'agent': {'agent_type': 'ppo', 'extra': ex}, 'training': tr}


def _build(cfgd):
    from experiments.configs import ExperimentConfig, build_experiment
    return build_experiment(ExperimentConfig.from_json(json.dumps(cfgd)))


@pytest.fixture
def ns_dir():
    d = ROOT / 'results' / '_exp4c_test'
    shutil.rmtree(d, ignore_errors=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _rand_state(env, rng, failed_frac=0.3):
    from env.mdp import State
    N = env.config.n_assets
    d = rng.uniform(0, 1.2, N)
    h = np.where(rng.uniform(size=N) < 0.15, rng.uniform(0.1, 1.0, N), 0.0)
    for i, j in env.zone_pairs:                 # reachable states never hold a pair closed
        if h[i] > 0 and h[j] > 0:
            h[j] = 0.0
    s = State(d, h, (rng.uniform(size=N) < 0.1).astype(float),
              (rng.uniform(size=N) < 0.2).astype(float), np.where(d >= 1, rng.integers(0, 10, N), 0).astype(float))
    s.t = int(rng.integers(0, env.config.T))
    return s


# ---------------------------------------------------------------------------
# 1. zone-splitting pairs
# ---------------------------------------------------------------------------

def test_zone_pairs_anaheim():
    assert _ana_env('ana20').zone_pairs == [(10, 13)]
    assert _ana_env('ana40').zone_pairs == [(10, 13), (18, 30), (26, 33)]
    assert _ana_env('ana80').zone_pairs == [(10, 13), (18, 30), (26, 33), (26, 45)]


def test_zone_pairs_sioux_falls_all_nodes_are_zones():
    from env.zone_pairs import n_zone_components, zone_nodes
    env, _a, _t = _build(_sf_cfg('_exp4c_test/zp'))
    assert env.network.first_thru_node == 0 or len(zone_nodes(env.network)) > 0
    assert n_zone_components(env.network, []) >= 1
    assert all(i < j for i, j in env.zone_pairs)
    P = env.pair_partner
    assert P.shape == (env.config.n_assets,) * 2 and (P == P.T).all()


# ---------------------------------------------------------------------------
# 2/3. MASK arm
# ---------------------------------------------------------------------------

def _agent(env, **kw):
    from agents.ppo import PPOAgent
    N = env.config.n_assets
    return PPOAgent(env=env, input_dim=5 * N + 1, n_assets=N, hidden_dims=[16, 16],
                    mini_batch_size=32, **kw)


def test_mask_blocks_when_partner_closed():
    env = _ana_env('ana40')
    agent = _agent(env, pair_mask=True)
    s = env.reset() if env.begin_episode('t', 0, 1) is None else env.reset()
    s.h[26] = 0.5                                   # partner of 33 under renovation
    m = agent.action_mask(s)
    base = env.feasible_actions(s)
    assert not m[33, 2] and base[33, 2]
    diff = np.argwhere(m != base)
    assert diff.tolist() == [[33, 2]]
    a = np.zeros(env.config.n_assets, dtype=int); a[33] = 2
    with pytest.raises(ValueError, match='pair mask'):
        agent.mask_for_action(s, a)
    # same-epoch co-start: the lower index keeps renovating, the partner is blocked
    s2 = env.reset(); a2 = np.zeros(env.config.n_assets, dtype=int); a2[26] = 2; a2[33] = 2
    with pytest.raises(ValueError):
        agent.mask_for_action(s2, a2)
    a3 = a2.copy(); a3[33] = 0
    assert not agent.mask_for_action(s2, a3)[33, 2]


def test_mask_never_costarts_and_stored_masks_are_exact():
    from env.zone_pairs import pair_hit
    from training.ppo_trainer import _collect_ppo_rollout
    env = _ana_env('ana40')
    agent = _agent(env, pair_mask=True)
    with torch.no_grad():                           # push the actor towards 'renovate'
        agent.actor._model[-1].bias.view(-1, 4)[:, 2] += 4.0
    torch.manual_seed(0)
    for k in range(2):
        buf = _collect_ppo_rollout(agent, env, 'training', k, 42)
        assert buf.pair_hits == 0
        M = np.stack(buf.masks)
        assert M[:, :, 0].all()
        S = torch.tensor(np.stack(buf.states)); A = torch.tensor(np.stack(buf.actions), dtype=torch.long)
        with torch.no_grad():
            lp, _ent = agent.log_probs_and_entropy(S, A, torch.tensor(M))
        np.testing.assert_allclose(lp.numpy(), np.array(buf.old_log_probs), atol=1e-4, rtol=1e-5)
        assert int((A == 2).sum()) > 40             # the bias did make it renovate a lot
    rng = np.random.default_rng(3)
    for _ in range(30):
        s = _rand_state(env, rng)
        a = agent.act(s)
        assert not pair_hit((s.h > 0) | (a == 2), agent.pair_partner)


# ---------------------------------------------------------------------------
# 4. default path unchanged
# ---------------------------------------------------------------------------

def test_default_path_bit_identical():
    from torch.distributions import Categorical
    env, agent, _t = _build(_sf_cfg('_exp4c_test/default'))
    assert agent.pair_mask is False and agent.reward_transform == 'none'
    rng = np.random.default_rng(5)
    for _ in range(5):
        s = _rand_state(env, rng)
        torch.manual_seed(1)
        a, lp, v, m = agent.act_with_info(s)
        torch.manual_seed(1)
        with torch.no_grad():                       # the pre-exp4c formulas, inline
            x = agent._state_to_tensor(s)
            logits = agent.actor.forward(x)[0]
            v_ref = agent._value_raw(x).item()
            m_ref = env.feasible_actions(s)
            logits[~m_ref] = -1e9
            dist = Categorical(logits=logits)
            a_ref = dist.sample()
            lp_ref = dist.log_prob(a_ref).sum().item()
        assert np.array_equal(a, a_ref.numpy()) and lp == lp_ref and v == v_ref
        assert np.array_equal(m, m_ref)
        assert np.array_equal(agent.act(s), agent.act(s))
    for c in (0.0, 1.0, 2.5e8, 8.3e10):
        assert agent.shape_reward(c) == -c
    S = torch.randn(7, agent.input_dim); A = torch.zeros(7, agent.n_assets, dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(agent._logits_for(S, A), agent.actor.forward(S))


# ---------------------------------------------------------------------------
# 5. AR arm
# ---------------------------------------------------------------------------

def test_ar_teacher_forced_matches_sequential_and_order_persists(tmp_path):
    env, _a, _t = _build(_sf_cfg('_exp4c_test/ar0'))
    N = env.config.n_assets
    order = np.arange(N)[::-1]
    agent = _agent(env, actor_arch='ar', ar_order=order)
    rng = np.random.default_rng(9)
    for _ in range(5):
        s = _rand_state(env, rng)
        a, lp, v, m = agent.act_with_info(s)
        assert np.array_equal(m, env.feasible_actions(s))
        assert all(m[i, a[i]] for i in range(N))
        with torch.no_grad():
            lp2, ent = agent.log_probs_and_entropy(
                agent._state_to_tensor(s), torch.tensor(a[None], dtype=torch.long), torch.tensor(m[None]))
        assert abs(float(lp2[0]) - lp) < 1e-4 and float(ent[0]) > 0
        g = agent.act(s)
        assert all(m[i, g[i]] for i in range(N))
    with pytest.raises(NotImplementedError):
        agent.actor.forward(torch.zeros(1, agent.input_dim))
    agent.save(str(tmp_path / 'ag'))
    fresh = _agent(env, actor_arch='ar')              # identity order until load
    assert np.array_equal(fresh.actor.order, np.arange(N))
    fresh.load(str(tmp_path / 'ag'))
    assert np.array_equal(fresh.actor.order, order)
    # update runs through the teacher-forced path
    from training.ppo_trainer import _collect_ppo_rollout
    buf = _collect_ppo_rollout(agent, env, 'training', 0, 42)
    st = agent.update_ppo(buf)
    assert np.isfinite(st['l_clip']) and np.isfinite(st['entropy'])


def test_ar_order_from_builder_puts_pair_members_first(ns_dir):
    env, agent, _t = _build(_sf_cfg('_exp4c_test/ar_order', agent_extra={'actor_arch': 'ar'}))
    p = ns_dir / 'ar_order' / 'ar_order.json'
    assert p.exists()
    info = json.loads(p.read_text())
    members = sorted({i for pr in env.zone_pairs for i in pr})
    assert sorted(info['order'][:len(members)]) == members
    assert info['pairs'] == [list(pr) for pr in env.zone_pairs]
    assert np.array_equal(agent.actor.order, np.array(info['order']))


# ---------------------------------------------------------------------------
# 6. PopArt
# ---------------------------------------------------------------------------

def test_popart_preserves_raw_values(tmp_path):
    env, _a, _t = _build(_sf_cfg('_exp4c_test/pa'))
    agent = _agent(env, value_norm='popart', popart_beta=0.05)
    X = torch.randn(32, agent.input_dim)
    rng = np.random.default_rng(1)
    with torch.no_grad():
        v0 = agent._value_raw(X).numpy().copy()
    for mean in (-3e10, -2.5e10):
        agent._update_return_stats(rng.normal(mean, 2e9, size=400))
        with torch.no_grad():
            v1 = agent._value_raw(X).numpy()
        assert np.abs(v1 - v0).max() <= 1e-5 * agent._ret_rms.std   # preserved to the return scale
        v0 = v1
    assert abs(agent._ret_rms.mean + 2.75e10) < 1e9
    agent.save(str(tmp_path / 'pa'))
    fresh = _agent(env, value_norm='popart')
    fresh.load(str(tmp_path / 'pa'))
    assert fresh._ret_rms.mean == agent._ret_rms.mean and fresh._ret_rms.n_updates == 2
    with torch.no_grad():
        np.testing.assert_allclose(fresh._value_raw(X).numpy(), agent._value_raw(X).numpy(), rtol=1e-6)
    agent.critic._build()                              # curriculum_reset_critic path
    agent._update_return_stats(rng.normal(-1e10, 1e9, size=100))
    # a Welford file loads into a PopArt agent
    w = _agent(env); w._ret_rms.update(rng.normal(-1e9, 1e8, 50)); w.save(str(tmp_path / 'w'))
    fresh.load(str(tmp_path / 'w'))
    assert abs(fresh._ret_rms.mean - w._ret_rms.mean) < 1.0


# ---------------------------------------------------------------------------
# 7. SYMLOG
# ---------------------------------------------------------------------------

def test_symlog_transforms_training_reward_only(ns_dir):
    from agents.ppo import symlog
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, trainer = _build(_sf_cfg('_exp4c_test/sl', training_extra={'reward_transform': 'symlog'}))
    env2, agent2, trainer2 = _build(_sf_cfg('_exp4c_test/sl_ref'))
    assert agent.reward_transform == 'symlog'
    assert agent.reward_cost_scale == pytest.approx(float(np.mean(env.config.c_ren)))
    for c in (0.0, 5e7, 8e10):
        assert agent.shape_reward(c) == -symlog(c / agent.reward_cost_scale)
    buf = _collect_ppo_rollout(agent, env, 'training', 0, 42)
    assert max(buf.rewards) <= 0 and min(buf.rewards) > -60
    ref = _collect_ppo_rollout(agent2, env2, 'training', 0, 42)
    assert min(ref.rewards) < -1e6
    # evaluation is untouched: same weights -> same euro cost
    agent2.actor._model.load_state_dict(agent.actor._model.state_dict())
    r1 = trainer.evaluate(n_episodes=1); r2 = trainer2.evaluate(n_episodes=1)
    assert r1['mean_cost'] == pytest.approx(r2['mean_cost'])
    assert r1['mean_cost'] > 1e6


# ---------------------------------------------------------------------------
# 8. pair_hits counting
# ---------------------------------------------------------------------------

def test_pair_hits_handmade_trace():
    from env.mdp import State
    from env.zone_pairs import count_pair_hits, pair_hit, partner_matrix
    from experiments.evaluate_checkpoints import _episode_costs
    P = partner_matrix([(0, 1)], 3)
    h = np.array([[0, 0, 0], [0.5, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]], float)   # t = 0..3
    a = np.array([[2, 2, 0], [0, 0, 0], [0, 2, 0], [0, 0, 0]], int)
    # t0: both start -> hit; t1: only 0 closed; t2: 0 closed, 1 starts -> hit; t3: tail
    assert count_pair_hits(h, a, P, T=3, t_rows=np.arange(4)) == 2
    assert count_pair_hits(h, a, P, T=None) == 3
    assert not pair_hit(np.array([True, False, True]), P)
    steps = []
    for t in range(4):
        s = State(np.zeros(3), h[t], np.zeros(3), np.zeros(3), np.zeros(3)); s.t = t
        steps.append({'t': t, 'state': s, 'action': a[t], 'cost': 1.0, 'c_travel': 0.5,
                      'c_maint': 0.25, 'c_risk': 0.25})
    rows = _episode_costs([steps], 0.9, P, 3)
    assert len(rows[0]) == 5 and rows[0][4] == 2
    assert _episode_costs([steps], 0.9)[0][4] == 0


# ---------------------------------------------------------------------------
# 9. generator
# ---------------------------------------------------------------------------

def test_generator_75_configs_pass_protocol_v2():
    if not ANA['ana40'].exists():
        pytest.skip('exp3 instances missing')
    sys.path.insert(0, str(ROOT / 'configs'))
    import gen_exp4_collapse as g
    from gen_exp3_configs import _arm_T
    runs = g.build(396_000, seeds=g.SEEDS)
    assert len(runs) == 90
    assert len(g.build(396_000)) == 36            # troubleshooting default: 2 seeds
    assert [r[2] for r in g.build(396_000, arms=['ANCHOR'])] == ['ANCHOR'] * 6
    reg = g.posthoc_registry()                     # 2026-10-18 eval-only re-run (9 cut passes)
    assert len(reg) == 9 and all(r['posthoc_only'] and r['skip_existing'] for r in reg)
    assert all((g.ROOT / r['config']).exists() for r in reg)
    assert {r['block'] for r in reg} == {'posthoc:AR', 'posthoc:GOEX', 'posthoc:POPART'}
    arms = {r[2] for r in runs}
    assert arms == {'MASK', 'AR', 'POPART', 'SYMLOG', 'GOEX', 'ANCHOR'}
    insts = {r[1]['instance'] for r in runs}
    assert insts == {f'instances/instance_{i}.json' for i in g.INSTANCES_C}
    for name, cfg, arm in runs:
        ref = _arm_T(cfg['instance'].split('instance_')[1][:-5], cfg['seed'])
        ref['training']['time_budget'] = 396_000
        ref['training']['posthoc_select_on_validation'] = True
        ref['run_name'] = cfg['run_name']
        got = json.loads(json.dumps(cfg))
        kw = got['agent']['extra'].get('ppo_kwargs', {})
        if arm == 'MASK':
            assert kw.pop('pair_mask') is True
        elif arm == 'AR':
            assert got['agent']['extra'].pop('actor_arch') == 'ar'
        elif arm == 'POPART':
            assert kw.pop('value_norm') == 'popart' and kw.pop('popart_beta') == g.POPART_BETA
        elif arm == 'SYMLOG':
            assert got['training'].pop('reward_transform') == 'symlog'
        elif arm == 'GOEX':
            assert got['training'].pop('goexplore') is True
        elif arm == 'ANCHOR':
            assert got['training'].pop('anchor') is True
        assert got == ref, f'{name}: differs from the T arm beyond its switch'
        assert cfg['run_name'].startswith('exp4_collapse/') and name.startswith('exp4c_')


# ---------------------------------------------------------------------------
# 10. process_results: --policy forwarded, --baseline-from, pair_hits column
# ---------------------------------------------------------------------------

def test_process_results_cli_forwards_policy_and_baseline_from(monkeypatch):
    import experiments.process_results as pr
    seen = {}
    monkeypatch.setattr(pr, 'process', lambda ns, **kw: seen.update(ns=ns, **kw) or [])
    monkeypatch.setattr(sys, 'argv', ['process_results.py', '--namespace', 'x', '--baseline', 'T',
                                      '--policy', 'selected', '--baseline-from', 'y'])
    pr.main()
    assert seen['ns'] == 'x' and seen['policy'] == 'selected' and seen['baseline_from'] == 'y'


def _write_run(d, inst_path, cost_rows, pair_hits=None, selected=False):
    d.mkdir(parents=True, exist_ok=True)
    (d / 'config.json').write_text(json.dumps({'instance': inst_path, 'network': 'sioux_falls',
                                               'seed': 42, 'agent': {'agent_type': 'ppo'}}))
    out = d / ('posthoc_eval_selected' if selected else 'posthoc_eval')
    out.mkdir()
    hdr = ['episode', 'disc_cost', 'c_travel', 'c_maint', 'c_risk'] + (['pair_hits'] if pair_hits is not None else [])
    with (out / 'eval_summary.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr)
        for i, c in enumerate(cost_rows):
            w.writerow([i, c, c / 2, c / 4, c / 4] + ([pair_hits[i]] if pair_hits is not None else []))
    if selected:
        (d / 'selected.json').write_text(json.dumps({'tag': 't_7200s'}))


def test_process_results_baseline_from_and_pair_hits(monkeypatch):
    import experiments.process_results as pr
    ns = ROOT / 'results' / '_exp4c_pr'; base = ROOT / 'results' / '_exp4c_pr_base'
    for d in (ns, base):
        shutil.rmtree(d, ignore_errors=True)
    try:
        inst = 'instances/instance_sf20.json'
        _write_run(ns / 'sf20_MASK_s42', inst, [10.0, 12.0, 11.0], pair_hits=[0, 0, 0], selected=True)
        _write_run(ns / 'sf20_MASK_s43', inst, [9.0, 13.0, 11.0], pair_hits=[0, 0, 0], selected=True)
        _write_run(base / 'sf20_T_s42', inst, [20.0, 20.0, 20.0], selected=True)
        _write_run(base / 'sf20_T_s43', inst, [20.0, 24.0, 22.0], selected=True)
        monkeypatch.setattr(pr, '_pair_hits_of_run',
                            lambda rd: pr._pair_hits_of_run.__wrapped__(rd) if False else _ph(rd))
        rows = pr.process('_exp4c_pr', baseline='T', baseline_from='_exp4c_pr_base',
                          policy='selected', out=str(ns / 'summary_selected.csv'))
        by = {(r['instance'], r['arm']): r for r in rows}
        assert set(by) == {('sf20', 'MASK'), ('sf20', 'T')}
        assert by[('sf20', 'T')]['eval_source'].endswith('@_exp4c_pr_base')
        assert by[('sf20', 'MASK')]['d_vs_base_pct'] == pytest.approx(-47.6, abs=0.2)
        assert by[('sf20', 'MASK')]['pair_hits'] == 0.0
        assert by[('sf20', 'T')]['pair_hits'] == ''
    finally:
        for d in (ns, base):
            shutil.rmtree(d, ignore_errors=True)


def _ph(rd):
    """pair_hits straight from the eval_summary column (no traces in the fixture)."""
    import experiments.process_results as pr
    p = pr._EVAL_PATH.get(rd.name)
    if p is None or not p.exists():
        return None
    vals = [float(r['pair_hits']) for r in csv.DictReader(io.open(p, newline=''))
            if r.get('pair_hits', '') not in ('', None)]
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------------------
# 11. end-to-end smoke per arm (~30 s each)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('arm', ['MASK', 'AR', 'POPART', 'SYMLOG'])
def test_smoke_run_per_arm(arm, ns_dir):
    from types import SimpleNamespace
    from experiments.run import _run_one
    run_dir = ns_dir / f'e2e_{arm}'
    extra = {'hidden_dims': [16, 16], 'ppo_kwargs': {'mini_batch_size': 32}}
    tr = {'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 2,
          'time_budget': 20.0, 'update_interval': 4, 'n_workers': 1, 'eval_seed': 42,
          'eval_interval_seconds': 4.0,            # training_log rows on a wall-clock cadence
          'curriculum_phase0_episodes': 0, 'defer_eval': True, 'snapshot_interval_seconds': 8.0,
          'posthoc_eval': True, 'posthoc_eval_episodes': 2, 'snapshot_eval_episodes': 2,
          'posthoc_select_on_validation': True, 'run_probes': False}
    if arm == 'MASK':
        extra['ppo_kwargs']['pair_mask'] = True
    elif arm == 'AR':
        extra['actor_arch'] = 'ar'
    elif arm == 'POPART':
        extra['ppo_kwargs'].update(value_norm='popart', popart_beta=0.05)
    else:
        tr['reward_transform'] = 'symlog'
    cfgp = ROOT / 'configs' / f'_exp4c_smoke_{arm}.json'
    cfgp.write_text(json.dumps({'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42,
                                'run_name': f'_exp4c_test/e2e_{arm}',
                                'instance': 'instances/instance_sf20.json',
                                'agent': {'agent_type': 'ppo', 'extra': extra}, 'training': tr}))
    try:
        _run_one(str(cfgp), SimpleNamespace(run_name=None, resume=None, workers=None), auto_resume=True)
        curve = list(csv.DictReader((run_dir / 'eval_curve.csv').open(newline='')))
        assert curve and 'mean_pair_hits' in curve[0] and curve[-1]['phase'] in ('final', 'agent')
        summ = list(csv.DictReader((run_dir / 'posthoc_eval' / 'eval_summary.csv').open(newline='')))
        assert summ and 'pair_hits' in summ[0]
        tl = list(csv.DictReader((run_dir / 'training_log.csv').open(newline='')))
        assert tl and 'pair_hits' in tl[0]
        if arm == 'MASK':
            assert all(float(r['pair_hits']) == 0 for r in summ)
        if arm == 'AR':
            assert (run_dir / 'ar_order.json').exists()
        norm = torch.load(run_dir / 'agent' / 'ppo_norm.pt', weights_only=False)
        assert norm['norm_kind'] == ('popart' if arm == 'POPART' else 'welford')
    finally:
        cfgp.unlink(missing_ok=True)
