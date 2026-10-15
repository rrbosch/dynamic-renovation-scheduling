"""ANCHOR arm (2026-10-15): KL penalty towards the frozen best-so-far actor."""
from __future__ import annotations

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


def _sf(run_name, training_extra=None):
    tr = {'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 1, 'time_budget': 5.0,
          'update_interval': 2, 'n_workers': 1, 'eval_seed': 42, 'curriculum_phase0_episodes': 0,
          'defer_eval': True, 'posthoc_eval': False}
    tr.update(training_extra or {})
    from experiments.configs import ExperimentConfig, build_experiment
    return build_experiment(ExperimentConfig.from_json(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42, 'run_name': run_name,
        'instance': 'instances/instance_sf20.json',
        'agent': {'agent_type': 'ppo', 'extra': {'hidden_dims': [16, 16], 'ppo_kwargs': {'mini_batch_size': 32}}},
        'training': tr})))


@pytest.fixture
def ns_dir():
    d = ROOT / 'results' / '_anchor_test'
    shutil.rmtree(d, ignore_errors=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def _batch(agent, env, k=0):
    from training.ppo_trainer import _collect_ppo_rollout
    return _collect_ppo_rollout(agent, env, 'training', k, 42)


def test_anchor_kl_zero_at_anchor_positive_after_change():
    env, agent, _t = _sf('_anchor_test/kl')
    buf = _batch(agent, env)
    S = torch.tensor(np.stack(buf.states)); A = torch.tensor(np.stack(buf.actions), dtype=torch.long)
    M = torch.tensor(np.stack(buf.masks))
    agent.set_anchor()
    assert agent.anchor_refreshes == 1 and agent.anchor_state is not None
    with torch.no_grad():
        kl0 = agent.anchor_kl(S, A, M)
    assert kl0.shape == (len(buf),) and float(kl0.abs().max()) < 1e-5
    with torch.no_grad():
        agent.actor._model[-1].bias.view(-1, 4)[:, 2].add_(0.5)   # shift one action (a uniform shift leaves softmax unchanged)
        kl1 = agent.anchor_kl(S, A, M)
    assert float(kl1.mean()) > 1e-3
    # the anchor is frozen: refreshing takes the CURRENT weights
    agent.set_anchor()
    with torch.no_grad():
        assert float(agent.anchor_kl(S, A, M).abs().max()) < 1e-5
    assert agent.anchor_refreshes == 2


def test_beta_adaptation_rule():
    env, agent, _t = _sf('_anchor_test/beta')
    N = agent.n_assets; agent.anchor_kl_target = 0.02; agent.anchor_beta = 0.5
    agent._adapt_anchor_beta(0.02 * N * 2.0)      # above 1.5x target -> double
    assert agent.anchor_beta == 1.0
    agent._adapt_anchor_beta(0.02 * N * 0.5)      # below target/1.5 -> halve
    assert agent.anchor_beta == 0.5
    agent._adapt_anchor_beta(0.02 * N)            # inside the band -> unchanged
    assert agent.anchor_beta == 0.5
    for _ in range(30):
        agent._adapt_anchor_beta(1e9)
    assert agent.anchor_beta == 1e3
    for _ in range(40):
        agent._adapt_anchor_beta(0.0)
    assert agent.anchor_beta == 1e-3


def test_penalty_keeps_policy_near_anchor():
    import copy
    env, agent, _t = _sf('_anchor_test/pull')
    buf = _batch(agent, env)
    S = torch.tensor(np.stack(buf.states)); A = torch.tensor(np.stack(buf.actions), dtype=torch.long)
    M = torch.tensor(np.stack(buf.masks))
    free = copy.deepcopy(agent)                    # same weights, no anchor
    agent.set_anchor(); agent.anchor_beta = 50.0; agent.anchor_kl_target = 1e-6
    torch.manual_seed(0); np.random.seed(0)
    st = agent.update_ppo(buf)
    torch.manual_seed(0); np.random.seed(0)
    free.update_ppo(buf)
    assert 'anchor_kl' in st and 'anchor_beta' in st and st['anchor_kl'] >= 0
    free.anchor_state = agent.anchor_state; free._anchor_actor = agent._anchor_actor   # measure both vs the same anchor
    with torch.no_grad():
        kl_anchored = float(agent.anchor_kl(S, A, M).mean())
        kl_free = float(free.anchor_kl(S, A, M).mean())
    assert kl_anchored < kl_free


def test_default_path_without_anchor_unchanged():
    env, agent, _t = _sf('_anchor_test/default')
    buf = _batch(agent, env)
    assert agent.anchor_state is None
    torch.manual_seed(3); np.random.seed(3)
    st = agent.update_ppo(buf)
    assert set(st) == {'l_clip', 'l_value', 'entropy', 'critic_ev'}


def test_trainer_refreshes_anchor_on_validation_gain(monkeypatch):
    env, agent, trainer = _sf('_anchor_test/trainer', training_extra={
        'anchor': True, 'anchor_val_episodes': 1, 'snapshot_interval_seconds': 10.0,
        'anchor_refresh_min_gain': 0.05})
    assert agent.anchor_beta == 0.5 and agent.anchor_kl_target == 0.02
    scores = iter([100.0, 97.0, 90.0, 95.0])       # -3 % (no refresh), -7 % (refresh), worse (no)
    calls = []
    monkeypatch.setattr(trainer, 'evaluate', lambda n, **kw: calls.append(kw) or {'mean_cost': next(scores)})
    buf = _batch(agent, env)
    trainer._anchor_update(0.0, buf, 2)             # arms the cadence, no validation yet
    assert calls == [] and agent.anchor_state is None
    trainer._anchor_update(5.0, buf, 2)             # inside the cadence: nothing
    assert calls == []
    trainer._anchor_update(10.0, buf, 2)            # first validation -> first anchor
    assert len(calls) == 1 and calls[0]['strict'] is False and calls[0]['eval_seed'] == 1042
    assert agent.anchor_refreshes == 1 and trainer._anchor_last['anchor_val_M'] == 100.0 / 1e6
    trainer._anchor_update(20.0, buf, 2)            # 97: not a 5 % gain
    assert agent.anchor_refreshes == 1 and trainer._anchor_last['val_mean_M'] == 97.0 / 1e6
    trainer._anchor_update(30.0, buf, 2)            # 90: refresh
    assert agent.anchor_refreshes == 2 and trainer._anchor_last['anchor_age_h'] == 0.0
    trainer._anchor_update(40.0, buf, 2)            # 95: worse, no refresh, age grows
    assert agent.anchor_refreshes == 2 and trainer._anchor_last['anchor_age_h'] == pytest.approx(10 / 3600)
    assert trainer._anchor_last['anchor_refreshes'] == 2
    # train_ema selector: refresh on a new best of the batch-reward EMA, no evaluation
    env2, agent2, tr2 = _sf('_anchor_test/ema', training_extra={'anchor': True, 'anchor_select': 'train_ema'})
    monkeypatch.setattr(tr2, 'evaluate', lambda *a, **k: pytest.fail('train_ema must not evaluate'))
    buf2 = _batch(agent2, env2)
    tr2._anchor_update(0.0, buf2, 2)
    assert agent2.anchor_refreshes == 1
    good = _batch(agent2, env2); good.rewards = [r * 0.5 for r in good.rewards]   # much better reward
    for _ in range(3):
        tr2._anchor_update(1.0, good, 2)
    assert agent2.anchor_refreshes >= 2


def test_end_to_end_anchor_arm_logs_columns(ns_dir):
    from types import SimpleNamespace
    from experiments.run import _run_one
    cfgp = ROOT / 'configs' / '_anchor_smoke.json'
    cfgp.write_text(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42, 'run_name': '_anchor_test/e2e',
        'instance': 'instances/instance_sf20.json',
        'agent': {'agent_type': 'ppo', 'extra': {'hidden_dims': [16, 16], 'ppo_kwargs': {'mini_batch_size': 32}}},
        'training': {'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 2, 'time_budget': 20.0,
                     'update_interval': 4, 'n_workers': 1, 'eval_seed': 42, 'eval_interval_seconds': 3.0,
                     'curriculum_phase0_episodes': 0, 'defer_eval': True, 'snapshot_interval_seconds': 5.0,
                     'posthoc_eval': True, 'posthoc_eval_episodes': 2, 'run_probes': False,
                     'anchor': True, 'anchor_val_episodes': 1}}))
    try:
        _run_one(str(cfgp), SimpleNamespace(run_name=None, resume=None, workers=None), auto_resume=True)
        tl = list(csv.DictReader((ns_dir / 'e2e' / 'training_log.csv').open(newline='')))
        last = tl[-1]
        for k in ('anchor_kl', 'anchor_beta', 'anchor_age_h', 'anchor_val_M', 'val_mean_M', 'anchor_refreshes'):
            assert k in last, k
        assert float(last['anchor_refreshes']) >= 1
        assert (ns_dir / 'e2e' / 'eval_curve.csv').exists()
    finally:
        cfgp.unlink(missing_ok=True)
