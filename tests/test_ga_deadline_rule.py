"""Deadline rule for GA/MA re-opt rounds (2026-11-13, Robbert): keep an exponentially weighted average
(alpha 0.1) of a generation's wall time; do not start a generation when the round's remaining time is
below reopt_gen_skip_frac x that average. Cheap setup: MA1 config on a duration-noise bcn20 instance,
null TAP, small budgets, in-episode t=0 round.
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / 'configs' / 'syn7_bcn20_gamma_cv05_dur160_MA1.json'


def _episode(skip_frac: float):
    from experiments.configs import ExperimentConfig, build_experiment
    raw = json.loads(CFG.read_text(encoding='utf8'))
    raw['tap_backend'] = 'null'
    raw['run_name'] = f'_test/deadline_{uuid.uuid4().hex[:8]}'
    raw.setdefault('training', {})['n_workers'] = 1
    raw['agent']['extra'].update(init_plan_path='', total_budget_s=1300.0, init_frac=20 / 1300,
                                 stall_seconds=30.0, reopt_gen_skip_frac=skip_frac)
    env, agent, trainer = build_experiment(ExperimentConfig.from_json(json.dumps(raw)))
    H = env.config.T + int(trainer.config.T_tail / env.config.dt)
    env.begin_episode('evaluation', 0, 42)
    state = env.reset()
    agent.on_episode_start('evaluation', 0, 42, env, H)
    return env, agent, state, ROOT / 'results' / raw['run_name']


@pytest.mark.skipif(not CFG.exists(), reason='syn7 configs not generated')
def test_round_not_started_when_average_generation_does_not_fit():
    env, agent, s, run_dir = _episode(0.5)
    try:
        a = agent.act(s)                                    # t=0: rule inactive, no averages
        assert agent._gen_ema is None
        s, _, _ = env.step(s, a)
        agent._gen_ema = 1e9                                # "a generation takes forever"
        a = agent.act(s)
        m = agent.step_metrics
        assert m['ga_round_t'] == 1 and m['ga_generations'] == 0
        assert m['ga_gen_deadline_stops'] == 1
        s, _, _ = env.step(s, a)
        agent._gen_ema = None                               # back to normal: generations run, average measured
        agent.act(s)
        m = agent.step_metrics
        assert m['ga_round_t'] == 2 and m['ga_generations'] >= 1
        # the measured average may also end this round early (a second, legitimate stop): >= 1
        assert m['ga_gen_ema_s'] > 0.0 and m['ga_gen_deadline_stops'] >= 1
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


@pytest.mark.skipif(not CFG.exists(), reason='syn7 configs not generated')
def test_rule_off_keeps_old_behaviour():
    env, agent, s, run_dir = _episode(0.0)
    try:
        a = agent.act(s)
        s, _, _ = env.step(s, a)
        agent._gen_ema = 1e9                                # ignored when the rule is off
        agent.act(s)
        m = agent.step_metrics
        assert m['ga_generations'] >= 1 and m['ga_gen_deadline_stops'] == 0
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
