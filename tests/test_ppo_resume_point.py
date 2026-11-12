"""PPO resume point (2026-11-12): every PPO run ends with <run>/resume/{agent/, resume_state.json} so a later
continuation can extend a shortened run (the sfg batch trains 44 h instead of 110 h)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent


def _cfg(arm_config: str, run_name: str) -> dict:
    cfg = json.loads((ROOT / 'configs' / arm_config).read_text())
    cfg['tap_backend'] = 'null'
    cfg['run_name'] = run_name
    tr = cfg['training']
    tr.update(n_episodes=4, update_interval=4, n_workers=1, time_budget=3600, posthoc_eval=False,
              defer_eval=True, snapshot_interval_seconds=0, eval_interval_seconds=10 ** 9)
    tr.pop('snapshot_dense_interval_seconds', None)
    tr.pop('snapshot_dense_until_seconds', None)
    return cfg


def _states_equal(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, dict):
            if not isinstance(y, dict) or not _states_equal(x, y):
                return False
        elif isinstance(x, torch.Tensor):
            if not torch.equal(x, y):
                return False
        elif isinstance(x, (list, tuple)):
            if len(x) != len(y) or any(not _states_equal({'_': p}, {'_': q}) for p, q in zip(x, y)):
                return False
        elif x != y:
            return False
    return True


@pytest.mark.parametrize('arm', ['sfg_sf20g_PADC_CO_T_s42.json', 'sfg_sf20g_T_s42.json'])
def test_resume_point_round_trip(arm, tmp_path):
    from experiments.configs import ExperimentConfig, build_experiment
    cfg = _cfg(arm, f'_pytest_resume/{Path(arm).stem}')
    env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    trainer.train()
    base = Path(trainer.logger.run_dir) / 'resume'
    st = json.loads((base / 'resume_state.json').read_text())
    assert st['global_ep'] == 4 and st['phase'] == 'T' and st['time_budget'] == 3600
    assert st['det_blend_final'] == st['true_det_blend']
    for f in ('ppo_actor.pt', 'ppo_critic.pt', 'ppo_norm.pt', 'ppo_optim.pt'):
        assert (base / 'agent' / f).exists(), f
    # a fresh agent of the same config reproduces weights AND optimizer moments
    _env2, fresh, _t2 = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    fresh.load(str(base / 'agent'))
    assert fresh.load_optimizers(str(base / 'agent'))
    assert _states_equal(fresh._optimizer_states(), agent._optimizer_states())
    for p, q in zip(fresh.actor._model.parameters(), agent.actor._model.parameters()):
        assert torch.equal(p, q)
    assert len(agent._optimizer_states()['critic']['state']) > 0          # moments were actually written


def test_load_optimizers_absent_file(tmp_path):
    from experiments.configs import ExperimentConfig, build_experiment
    cfg = _cfg('sfg_sf20g_T_s42.json', '_pytest_resume/absent')
    _env, agent, _t = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    assert agent.load_optimizers(str(tmp_path)) is False
