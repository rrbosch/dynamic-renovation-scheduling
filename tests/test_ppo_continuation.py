"""PPO continuation (training.continue_from, 2026-12-08): a finished run is extended from its resume point.

Decision #35: PPO runs get 48 h, extensions up to 5 days. The continuation loads <run>/resume/ (weights, return
normalisation, Adam moments), resumes Phase 2 at the saved episode index and elapsed time, skips HT / Phase 0 /
Phase 1, and moves the first run's evaluation outputs to <run>/pre_extension_<h>h/ before writing new ones.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_ppo_resume_point import _cfg, _states_equal       # noqa: E402


@pytest.mark.parametrize('arm', ['sfg_sf20g_PADC_CO_T_s42.json', 'sfg_sf20g_T_s42.json'])
def test_continuation_resumes_the_same_run(arm):
    from experiments.configs import ExperimentConfig, build_experiment
    run = f'_pytest_continue/{Path(arm).stem}'
    import shutil
    shutil.rmtree(ROOT / 'results' / run, ignore_errors=True)       # a previous test run's dir
    cfg = _cfg(arm, run)
    _env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    trainer.train()
    run_dir = Path(trainer.logger.run_dir)
    st1 = json.loads((run_dir / 'resume' / 'resume_state.json').read_text())
    (run_dir / 'selected.json').write_text('{"tag": "interval"}')        # stands in for the first eval

    cont = json.loads(json.dumps(cfg))
    cont['training'].update(continue_from=f'results/{run}', time_budget=7200)
    _env2, agent2, trainer2 = build_experiment(ExperimentConfig.from_json(json.dumps(cont)))
    state = trainer2._load_continuation()
    assert state['global_ep'] == st1['global_ep'] == 4
    assert _states_equal(agent2._optimizer_states(), agent._optimizer_states())   # Adam moments restored
    tag = run_dir / f"pre_extension_{st1['elapsed_seconds'] / 3600:.0f}h"
    assert (tag / 'selected.json').exists() and not (run_dir / 'selected.json').exists()
    assert (tag / 'resume' / 'resume_state.json').exists()

    _env3, _agent3, trainer3 = build_experiment(ExperimentConfig.from_json(json.dumps(cont)))
    trainer3.train()                                                    # 4 more Phase-2 episodes
    st2 = json.loads((run_dir / 'resume' / 'resume_state.json').read_text())
    assert st2['global_ep'] == 8 and st2['time_budget'] == 7200
    assert st2['elapsed_seconds'] >= st1['elapsed_seconds']


def test_continuation_refuses_a_budget_already_spent():
    from experiments.configs import ExperimentConfig, build_experiment
    run = '_pytest_continue/budget'
    cfg = _cfg('sfg_sf20g_T_s42.json', run)
    _e, _a, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(cfg)))
    trainer.train()
    cont = json.loads(json.dumps(cfg))
    cont['training'].update(continue_from=f'results/{run}', time_budget=0.001)
    _e2, _a2, t2 = build_experiment(ExperimentConfig.from_json(json.dumps(cont)))
    with pytest.raises(ValueError):
        t2._load_continuation()
