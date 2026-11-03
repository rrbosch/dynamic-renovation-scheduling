"""exp5-perasset (2026-11-03): the per-asset actor + per-asset critic combination (PADC),
the dense-early snapshot schedule, and the generator. See configs/gen_exp5_perasset.py."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / 'tests', ROOT / 'configs'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip('torch')
from test_exp5_bcn80diag import _build, _cfg, _rand_state, ns_dir, sf_inst  # noqa: E402,F401


def _padc(sf_inst, name='padc'):
    return _build(_cfg(f'_exp5d_test/{name}', sf_inst, agent_extra={
        'actor_arch': 'per_asset', 'ppo_kwargs': {'critic_mode': 'asset'}},
        training_extra={'reward_transform': 'none'}))


# ---------------------------------------------------------------------------
# 1. PADC: per-asset actor under the per-asset critic
# ---------------------------------------------------------------------------

def test_padc_update_and_save_load(sf_inst, ns_dir, tmp_path):
    from agents.fn.policy import PerAssetPolicyNetwork
    from agents.ppo import RolloutBuffer
    from training.ppo_trainer import _collect_ppo_rollout
    env, agent, _t = _padc(sf_inst)
    assert isinstance(agent.actor, PerAssetPolicyNetwork) and agent.critic_mode == 'asset'
    merged = RolloutBuffer.merge([_collect_ppo_rollout(agent, env, 'training', i, 42) for i in range(2)])
    assert merged._adv_mat.shape == (len(merged), env.config.n_assets)
    a0 = [p.detach().clone() for p in agent.actor._model.parameters()]
    c0 = [p.detach().clone() for p in agent.asset_critic.parameters()]
    stats = agent.update_ppo(merged)
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(p, q) for p, q in zip(a0, agent.actor._model.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(c0, agent.asset_critic.parameters()))
    agent.save(str(tmp_path / 'ag'))
    env2, agent2, _t2 = _padc(sf_inst, 'padc2')
    agent2.load(str(tmp_path / 'ag'))
    rng = np.random.default_rng(3)
    for _ in range(5):
        s = _rand_state(env, rng)
        assert agent2.predict_value(s) == pytest.approx(agent.predict_value(s))
        assert np.array_equal(agent2.act(s), agent.act(s))


# ---------------------------------------------------------------------------
# 2. dense-early snapshot schedule
# ---------------------------------------------------------------------------

def test_snapshot_schedule_defaults_off():
    from training.ppo_trainer import PPOConfig, snapshot_interval
    assert PPOConfig.snapshot_dense_interval_seconds == 0.0
    assert PPOConfig.snapshot_dense_until_seconds == 0.0
    cfg = PPOConfig(snapshot_interval_seconds=7200.0)
    assert all(snapshot_interval(cfg, e) == 7200.0 for e in (0.0, 100.0, 1e6))


def test_snapshot_schedule_dense_then_normal():
    import gen_exp5_perasset as g
    from training.ppo_trainer import PPOConfig, snapshot_interval
    cfg = PPOConfig(**g.SNAPSHOT)
    assert snapshot_interval(cfg, 0.0) == 1800.0
    assert snapshot_interval(cfg, 43199.0) == 1800.0
    assert snapshot_interval(cfg, 43200.0) == 10800.0
    # the schedule the trainer would produce over the 110 h budget (snapshot when due)
    t, last, snaps = 0.0, 0.0, []
    while t < 396000.0:
        t += 60.0
        if t - last >= snapshot_interval(cfg, t):
            snaps.append(t); last = t
    assert sum(s < 43200.0 for s in snaps) == 23          # 0.5 h ... 11.5 h; the next one at 14.5 h
    assert 55 <= len(snaps) <= 58


def test_snapshot_schedule_keys_reach_the_trainer(sf_inst, ns_dir):
    import gen_exp5_perasset as g
    _env, _agent, trainer = _build(_cfg('_exp5d_test/sched', sf_inst, training_extra=dict(g.SNAPSHOT)))
    assert trainer.config.snapshot_dense_interval_seconds == 1800.0
    assert trainer.config.snapshot_dense_until_seconds == 43200.0
    assert trainer.config.snapshot_interval_seconds == 10800.0


# ---------------------------------------------------------------------------
# 3. generator
# ---------------------------------------------------------------------------

def test_generator_sixteen_configs():
    import gen_exp5 as g5
    import gen_exp5_perasset as g
    budget = 396000
    entries = g.build(budget)[:16]                  # block 1 (block 2: test_exp5_perasset2.py)
    assert all(b in dict(g.ARMS) for _s, _c, b in entries)
    cells = {('_'.join(c['run_name'].split('/')[1].split('_')[:2]), b) for _s, c, b in entries}
    assert ('bcn80_mk', 'DECOMP_T') not in cells and ('bcn80_mk', 'PADC_T') in cells
    assert [int(s.rsplit('_s', 1)[1]) for s, _c, _b in entries] == [42] * 8 + [43] * 8
    snap = set(g.SNAPSHOT)
    for stem, cfg, arm in entries:
        inst = '_'.join(cfg['run_name'].split('/')[1].split('_')[:2])
        seed = int(stem.rsplit('_s', 1)[1])
        assert cfg['run_name'] == f'exp5_perasset/{inst}_{arm}_s{seed}'
        base = g5.ladder_config(inst, 'T', seed, budget)
        tr, btr = cfg['training'], base['training']
        diff = {k for k in set(tr) | set(btr) if tr.get(k) != btr.get(k)}
        ex, bex = dict(cfg['agent']['extra']), dict(base['agent']['extra'])
        kw = dict(ex.pop('ppo_kwargs', {})); bkw = dict(bex.pop('ppo_kwargs', {}))
        assert all(tr[k] == v for k, v in g.SNAPSHOT.items())
        if arm in ('PADC_T', 'DECOMP_T'):
            assert diff == snap | {'reward_transform'} and tr['reward_transform'] == 'none'
            assert kw.pop('critic_mode') == 'asset' and kw == bkw
        else:
            assert diff == snap and kw == bkw
        if arm in ('PADC_T', 'PERASSET_T'):
            assert ex.pop('actor_arch') == 'per_asset'
        assert ex == bex


# ---------------------------------------------------------------------------
# 4. end-to-end smoke of the PADC arm (posthoc selection included)
# ---------------------------------------------------------------------------

def test_smoke_run_padc(sf_inst, ns_dir):
    from types import SimpleNamespace
    from experiments.run import _run_one
    import gen_exp5_perasset as g
    run_dir = ns_dir / 'e2e_padc'
    cfgd = _cfg('_exp5d_test/e2e_padc', sf_inst, training_extra={
        'time_budget': 20.0, 'update_interval': 4, 'n_eval_episodes': 2,
        'eval_interval_seconds': 4.0, 'snapshot_interval_seconds': 8.0,
        'snapshot_dense_interval_seconds': 3.0, 'snapshot_dense_until_seconds': 9.0,
        'posthoc_eval': True, 'posthoc_eval_episodes': 2, 'snapshot_eval_episodes': 2,
        'posthoc_select_on_validation': True, 'run_probes': False, 'reward_transform': 'symlog'})
    g._arm_PADC_T(cfgd)
    cfgp = ROOT / 'configs' / '_exp5p_smoke_padc.json'
    cfgp.write_text(json.dumps(cfgd))
    try:
        _run_one(str(cfgp), SimpleNamespace(run_name=None, resume=None, workers=None), auto_resume=True)
        curve = list(csv.DictReader((run_dir / 'eval_curve.csv').open(newline='')))
        assert curve and curve[-1]['phase'] in ('final', 'agent')
        assert all(float(r['mean']) > 0 for r in curve)
        assert (run_dir / 'selected.json').exists()
        assert (run_dir / 'agent' / 'ppo_asset_critic.pt').exists()
    finally:
        cfgp.unlink(missing_ok=True)
