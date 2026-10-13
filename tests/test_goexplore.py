"""Surprise-prioritised Go-Explore restarts (training/goexplore.py, exp4-collapse GOEX arm)."""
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

from training.goexplore import (GoExploreArchive, priority_from_delta, restart_first_action,  # noqa: E402
                                td_errors)


def _sf(run_name, training_extra=None, agent_extra=None):
    tr = {'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 1, 'time_budget': 5.0,
          'update_interval': 2, 'n_workers': 1, 'eval_seed': 42, 'curriculum_phase0_episodes': 0,
          'defer_eval': True, 'posthoc_eval': False}
    tr.update(training_extra or {})
    ex = {'hidden_dims': [16, 16], 'ppo_kwargs': {'mini_batch_size': 32}}
    ex.update(agent_extra or {})
    from experiments.configs import ExperimentConfig, build_experiment
    return build_experiment(ExperimentConfig.from_json(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42, 'run_name': run_name,
        'instance': 'instances/instance_sf20.json', 'agent': {'agent_type': 'ppo', 'extra': ex},
        'training': tr})))


@pytest.fixture
def ns_dir():
    d = ROOT / 'results' / '_gox_test'
    shutil.rmtree(d, ignore_errors=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_priority_and_td_errors():
    assert priority_from_delta(0.0, 1e10) == 0.0
    assert abs(priority_from_delta(8e10, 1e10) - np.log1p(8.0)) < 1e-12
    d = td_errors([-1.0, -2.0, -3.0], [10.0, 5.0, 1.0], 0.5)
    np.testing.assert_allclose(d, [-1 + 2.5 - 10, -2 + 0.5 - 5, -3 + 0 - 1])


def test_archive_store_sample_rescore_staleness():
    from env.mdp import State
    N = 3
    arch = GoExploreArchive(capacity=4, store_scale=1.0, alpha=1.0, staleness=0.1, seed=1)
    st = lambda k: State(np.full(N, 0.1 * k), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N))
    a = np.zeros(N, int)
    # a tiny surprise is almost never stored, a huge one always
    assert not any(arch.maybe_store(st(0), 0, a, 1e6, 1e10, ep=0) for _ in range(20))
    assert arch.maybe_store(st(1), 5, a, 5e11, 1e10, ep=1)
    for k in range(2, 6):                       # fills to capacity, evicts the lowest priority
        arch.maybe_store(st(k), k, a, (k + 1) * 1e11, 1e10, ep=k)
    assert len(arch) == 4 and min(arch.priority) >= priority_from_delta(4e11, 1e10) - 1e-9   # 3e11 evicted
    # sampling favours high priority; staleness pulls old entries back
    counts = np.zeros(4)
    for _ in range(400):
        counts[arch.sample(ep=10)] += 1
    assert counts[int(np.argmax(arch.priority))] == counts.max()
    k = int(np.argmin(arch.priority))
    arch.rescore(k, 0.0, 1e10, ep=50)
    assert arch.priority[k] == 0.0 and arch.scored_ep[k] == 50 and arch.n_rescored == 1
    m = arch.metrics(ep=60)
    assert m['gox_archive'] == 4 and m['gox_age_mean'] > 0
    s, t, act = arch.entry(k)
    assert t == arch.t[k] and s is not arch.states[k]


def test_restart_first_action_rule():
    from env.mdp import InfraEnv
    env, agent, _t = _sf('_gox_test/rule')
    N = env.config.n_assets
    REN = InfraEnv.ACTION_RENOVATE
    rng = np.random.default_rng(0)
    env.begin_episode('t', 0, 1); s = env.reset()
    with torch.no_grad():                        # make renovation the likely choice
        agent.actor._model[-1].bias.view(-1, 4)[:, REN] += 3.0
    archived = np.zeros(N, int); archived[[2, 5, 9]] = REN
    for _ in range(20):
        a, lp, v, m = restart_first_action(agent, s, archived, rng)
        starts = set(np.flatnonzero(a == REN).tolist())
        assert starts <= {2, 5, 9} and len(starts) <= 2          # not more, at least one fewer
        assert all(m[i, a[i]] for i in range(N))
        with torch.no_grad():
            lp2, _ = agent.log_probs_and_entropy(agent._state_to_tensor(s), torch.tensor(a[None]),
                                                 torch.tensor(m[None]))
        assert abs(float(lp2[0]) - lp) < 1e-4                    # mask stored = mask sampled
    # exception: archived action started nothing -> exactly one renovation forced
    for _ in range(10):
        a, lp, v, m = restart_first_action(agent, s, np.zeros(N, int), rng)
        assert int((a == REN).sum()) == 1
    # archived starts that are no longer feasible are ignored
    s2 = s.copy(); s2.h[2] = 0.5; s2.h[5] = 0.5
    arch2 = np.zeros(N, int); arch2[[2, 5]] = REN
    a, *_ = restart_first_action(agent, s2, arch2, rng)
    assert int((a == REN).sum()) == 1 and a[2] != REN and a[5] != REN


def test_restarted_episode_starts_at_archived_state():
    from training.ppo_trainer import _collect_ppo_rollout
    from env.mdp import InfraEnv
    env, agent, _t = _sf('_gox_test/restart')
    buf0 = _collect_ppo_rollout(agent, env, 'training', 0, 42, keep_states=True)
    T = env.config.T
    assert len(buf0) == T and len(buf0.state_objs) == T and buf0.state_objs[7].t == 7
    s7 = buf0.state_objs[7]; a7 = buf0.actions[7]
    buf1 = _collect_ppo_rollout(agent, env, 'goexplore', 1, 42, restart=(s7, 7, a7, 3), keep_states=True)
    assert len(buf1) == T - 7 and buf1.restart_entry == 3 and buf1.state_objs[0].t == 7
    np.testing.assert_allclose(buf1.states[0], agent._state_to_tensor(s7).squeeze(0).numpy())
    REN = InfraEnv.ACTION_RENOVATE
    S = set(np.flatnonzero(a7 == REN).tolist())
    new = set(np.flatnonzero(buf1.actions[0] == REN).tolist())
    assert (new <= S and len(new) < len(S)) if S else len(new) == 1
    # the default path keeps no State copies and no restart record
    buf2 = _collect_ppo_rollout(agent, env, 'training', 2, 42)
    assert buf2.state_objs == [] and buf2.restart_entry is None


@pytest.mark.parametrize('workers', [1, 2])
def test_trainer_batch_with_goexplore_logs_metrics(ns_dir, workers):
    env, agent, trainer = _sf(f'_gox_test/batch{workers}',
                              training_extra={'goexplore': True, 'goexplore_restart_prob': 0.9,
                                              'goexplore_store_scale': 0.05, 'n_workers': workers,
                                              'update_interval': 4})
    assert trainer.gox is not None
    b1 = trainer._collect_batch(trainer.env, 'training', 0, 4)      # fills the archive
    assert len(trainer.gox) > 0 and trainer._gox_last['gox_restarts'] == 0.0
    b2 = trainer._collect_batch(trainer.env, 'training', 4, 4)      # restarts from it
    assert trainer._gox_last['gox_restarts'] > 0 and trainer._gox_last['gox_age_sampled'] >= 0
    assert trainer.gox.n_rescored > 0
    assert len(b2) < 4 * env.config.T                                 # restarted episodes are shorter
    stats = agent.update_ppo(b2)
    assert np.isfinite(stats['l_clip'])
    off_env, off_agent, off_trainer = _sf('_gox_test/off')
    assert off_trainer.gox is None and off_trainer._gox_last == {}


def test_end_to_end_goex_arm_logs_columns(ns_dir):
    from types import SimpleNamespace
    from experiments.run import _run_one
    cfgp = ROOT / 'configs' / '_gox_smoke.json'
    cfgp.write_text(json.dumps({
        'network': 'sioux_falls', 'tap_backend': 'null', 'seed': 42, 'run_name': '_gox_test/e2e',
        'instance': 'instances/instance_sf20.json',
        'agent': {'agent_type': 'ppo', 'extra': {'hidden_dims': [16, 16], 'ppo_kwargs': {'mini_batch_size': 32}}},
        'training': {'n_episodes': 100000, 'eval_interval': 10**9, 'n_eval_episodes': 2, 'time_budget': 15.0,
                     'update_interval': 4, 'n_workers': 1, 'eval_seed': 42, 'eval_interval_seconds': 3.0,
                     'curriculum_phase0_episodes': 0, 'defer_eval': True, 'posthoc_eval': True,
                     'posthoc_eval_episodes': 2, 'run_probes': False, 'goexplore': True,
                     'goexplore_store_scale': 0.05}}))
    try:
        _run_one(str(cfgp), SimpleNamespace(run_name=None, resume=None, workers=None), auto_resume=True)
        tl = list(csv.DictReader((ns_dir / 'e2e' / 'training_log.csv').open(newline='')))
        assert tl and all(k in tl[-1] for k in ('gox_restarts', 'gox_archive', 'gox_age_mean', 'gox_age_sampled', 'gox_prio_mean'))
        assert float(tl[-1]['gox_archive']) > 0
    finally:
        cfgp.unlink(missing_ok=True)
